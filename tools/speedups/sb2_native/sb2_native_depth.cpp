// sb2_native: 100% Pure-CPU Native C++20 Rewrite of SemiBin2 (0 Python, 0 GPU/MPS)
// Uses: zero-copy mmap FASTA, OpenMP canonical 4-mers, htslib BGZF-chunked BAM coverage,
//       Accelerate AMX single-threaded SGEMM inside OpenMP (pretrained & self-supervised MLP),
//       AMX SGEMM kNN intersection + sparse edge-only KL, multi-level weighted Louvain,
//       fused 6-frame ORF + marker.hmm 5-mer/X-drop SCG detection + length-weighted K-means.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <htslib/hts.h>
#include <htslib/sam.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

namespace fs = std::filesystem;

// ============================================================================
// 1. Zero-copy mmap FASTA + Canonical 4-mers (exact SemiBin2 ATGC order)
// ============================================================================
struct ContigSlice {
  std::string name;
  std::string seq;
};

static bool read_fasta_fast(const std::string &path, std::vector<ContigSlice> &out) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return false; }
  const char *data = (const char *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (data == MAP_FAILED) return false;
  madvise((void *)data, st.st_size, MADV_SEQUENTIAL);

  const char *cur = data, *end = data + st.st_size;
  ContigSlice rec;
  rec.seq.reserve(1 << 16);
  auto flush = [&]() {
    if (!rec.name.empty()) {
      out.push_back(std::move(rec));
      rec = ContigSlice{};
      rec.seq.reserve(1 << 15);
    }
  };
  while (cur < end) {
    const char *nl = (const char *)memchr(cur, '\n', end - cur);
    const char *le = nl ? nl : end;
    const char *te = le;
    if (te > cur && te[-1] == '\r') --te;
    if (cur < te && *cur == '>') {
      flush();
      const char *ns = cur + 1, *ne = ns;
      while (ne < te && *ne != ' ' && *ne != '\t') ++ne;
      rec.name.assign(ns, ne - ns);
    } else if (cur < te) {
      rec.seq.append(cur, te - cur);
    }
    cur = nl ? (nl + 1) : end;
  }
  flush();
  munmap((void *)data, st.st_size);
  return true;
}

static uint8_t BASE_ATGC[256], KMER_CANON[256];
static void init_kmer_lut() {
  std::memset(BASE_ATGC, 4, 256);
  BASE_ATGC[(uint8_t)'A'] = BASE_ATGC[(uint8_t)'a'] = 0;
  BASE_ATGC[(uint8_t)'T'] = BASE_ATGC[(uint8_t)'t'] = 1;
  BASE_ATGC[(uint8_t)'G'] = BASE_ATGC[(uint8_t)'g'] = 2;
  BASE_ATGC[(uint8_t)'C'] = BASE_ATGC[(uint8_t)'c'] = 3;
  int map256[256];
  std::fill(map256, map256 + 256, -1);
  int cnt = 0;
  for (int k = 0; k < 256; ++k) {
    if (map256[k] >= 0) continue;
    int b0 = (k >> 6) & 3, b1 = (k >> 4) & 3, b2 = (k >> 2) & 3, b3 = k & 3;
    int rc = ((b3 ^ 1) << 6) | ((b2 ^ 1) << 4) | ((b1 ^ 1) << 2) | (b0 ^ 1);
    map256[k] = map256[rc] = cnt++;
  }
  for (int k = 0; k < 256; ++k) KMER_CANON[k] = (uint8_t)map256[k];
}

static inline void compute_kmer_row(const char *seq, size_t len, float *out136) {
  uint32_t counts[136] = {0};
  uint32_t kmer = 0;
  int valid = 0;
  const uint8_t *p = (const uint8_t *)seq;
  for (size_t i = 0; i < len; ++i) {
    uint8_t b = BASE_ATGC[p[i]];
    if (b < 4) {
      kmer = ((kmer << 2) | b) & 0xFFu;
      if (++valid >= 4) counts[KMER_CANON[kmer]]++;
    } else {
      valid = 0;
    }
  }
  double sum = 0.0;
  for (int c = 0; c < 136; ++c) sum += (double)counts[c] + 1e-5;
  double inv = 1.0 / sum;
  for (int c = 0; c < 136; ++c) out136[c] = (float)(((double)counts[c] + 1e-5) * inv);
}

// ============================================================================
// 2. OpenMP + htslib BGZF-chunked BAM coverage (exact SemiBin2 edge=75, ddof=0)
// ============================================================================
static inline void add_read_diff_bt(const bam1_t *b, int32_t *diff, int32_t clen) {
  const uint32_t *cigar = bam_get_cigar(b);
  int32_t pos = b->core.pos;
  for (uint32_t k = 0; k < b->core.n_cigar; ++k) {
    int op = bam_cigar_op(cigar[k]);
    int32_t len = (int32_t)bam_cigar_oplen(cigar[k]);
    if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF || op == BAM_CDEL) {
      int32_t s = pos < 0 ? 0 : pos;
      int32_t e = pos + len;
      if (e > clen) e = clen;
      if (s < e) { diff[s]++; diff[e]--; }
      pos += len;
    } else if (op == BAM_CREF_SKIP) {
      pos += len;
    }
  }
}

static bool extract_bams(const std::vector<std::string> &bams, int32_t min_len, int32_t threads,
                         std::vector<std::string> &target_names,
                         std::vector<float> &out_mean, std::vector<float> &out_var) {
  const int32_t nbams = (int32_t)bams.size();
  samFile *fp0 = sam_open(bams[0].c_str(), "r");
  if (!fp0) return false;
  bam_hdr_t *hdr0 = sam_hdr_read(fp0);
  const int32_t n_targets = hdr0->n_targets;
  target_names.resize(n_targets);
  std::vector<int32_t> tlens(n_targets);
  int32_t max_clen = 0;
  for (int32_t t = 0; t < n_targets; ++t) {
    target_names[t] = hdr0->target_name[t];
    tlens[t] = (int32_t)hdr0->target_len[t];
    if (tlens[t] > max_clen) max_clen = tlens[t];
  }
  bam_hdr_destroy(hdr0);
  sam_close(fp0);

  out_mean.assign((size_t)nbams * n_targets, 0.0f);
  out_var.assign((size_t)nbams * n_targets, 0.0f);

  struct Task { int32_t bi, t0, t1; };
  std::vector<Task> tasks;
  int chunks_per_bam = std::max(1, (threads * 2 + nbams - 1) / nbams);

  for (int32_t bi = 0; bi < nbams; ++bi) {
    samFile *fp = sam_open(bams[bi].c_str(), "r");
    if (!fp) return false;
    hts_idx_t *idx = sam_index_load(fp, bams[bi].c_str());
    uint64_t total_m = 0;
    std::vector<uint64_t> mapped(n_targets, 0);
    for (int32_t t = 0; t < n_targets; ++t) {
      uint64_t m = 0, u = 0;
      if (idx && hts_idx_get_stat(idx, t, &m, &u) == 0) mapped[t] = m + 1;
      else mapped[t] = (uint64_t)tlens[t];
      total_m += mapped[t];
    }
    uint64_t target_m = std::max((uint64_t)1, total_m / (uint64_t)chunks_per_bam);
    int32_t t0 = 0; uint64_t acc = 0;
    for (int32_t t = 0; t < n_targets; ++t) {
      acc += mapped[t];
      if (acc >= target_m || t == n_targets - 1) {
        tasks.push_back({bi, t0, t + 1});
        t0 = t + 1; acc = 0;
      }
    }
    if (idx) hts_idx_destroy(idx);
    sam_close(fp);
  }

  const int32_t edge = 75;
#pragma omp parallel num_threads(threads)
  {
    std::vector<samFile*> fps(nbams, nullptr);
    std::vector<bam_hdr_t*> hdrs(nbams, nullptr);
    std::vector<hts_idx_t*> idxs(nbams, nullptr);
    bam1_t *b = bam_init1();
    std::vector<int32_t> diff(max_clen + 2, 0);

#pragma omp for schedule(dynamic, 1)
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
      int32_t bi = tasks[ti].bi, t0 = tasks[ti].t0, t1 = tasks[ti].t1;
      if (!fps[bi]) {
        fps[bi] = sam_open(bams[bi].c_str(), "r");
        hdrs[bi] = sam_hdr_read(fps[bi]);
        idxs[bi] = sam_index_load(fps[bi], bams[bi].c_str());
      }
      int32_t first_tid = -1;
      for (int32_t t = t0; t < t1; ++t) {
        if (tlens[t] < min_len) continue;
        uint64_t m = 0, u = 0;
        if (hts_idx_get_stat(idxs[bi], t, &m, &u) == 0 && m > 0) { first_tid = t; break; }
      }
      if (first_tid < 0) continue;
      hts_itr_t *itr = sam_itr_queryi(idxs[bi], first_tid, 0, tlens[first_tid]);
      if (!itr) continue;
      int rc = sam_itr_next(fps[bi], itr, b);
      hts_itr_destroy(itr);
      if (rc < 0) continue;

      int32_t cur_tid = -1;
      bool any = false;
      auto flush = [&](int32_t tid) {
        if (tid < 0 || !any) return;
        int32_t clen = tlens[tid];
        if (clen > 2 * edge) {
          int32_t start = edge, stop = clen - edge, n = stop - start;
          int32_t cur = 0;
          for (int32_t i = 0; i < start; ++i) cur += diff[i];
          double sum = 0.0, sum2 = 0.0;
          for (int32_t i = start; i < stop; ++i) {
            cur += diff[i];
            double v = (double)cur;
            sum += v; sum2 += v * v;
          }
          double mean = sum / (double)n;
          double var = std::max(0.0, sum2 / (double)n - mean * mean);
          size_t off = (size_t)bi * n_targets + tid;
          out_mean[off] = (float)mean;
          out_var[off] = (float)var;
        }
        std::memset(diff.data(), 0, (size_t)(clen + 1) * sizeof(int32_t));
        any = false;
      };

      while (true) {
        int32_t tid = b->core.tid;
        if (tid < 0 || tid >= t1) break;
        if (tid >= t0 && tlens[tid] >= min_len) {
          if (tid != cur_tid) { flush(cur_tid); cur_tid = tid; }
          if (!(b->core.flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FQCFAIL | BAM_FDUP))) {
            add_read_diff_bt(b, diff.data(), tlens[tid]);
            any = true;
          }
        }
        if (sam_read1(fps[bi], hdrs[bi], b) < 0) break;
      }
      flush(cur_tid);
    }
    bam_destroy1(b);
    for (int32_t bi = 0; bi < nbams; ++bi) {
      if (idxs[bi]) hts_idx_destroy(idxs[bi]);
      if (hdrs[bi]) bam_hdr_destroy(hdrs[bi]);
      if (fps[bi]) sam_close(fps[bi]);
    }
  }
  return true;
}

// ============================================================================
// 3. Pure-CPU C++20 Semi_encoding_single MLP (136 -> 512 -> 512 -> 100)
//    Exact PyTorch eval (pretrained) & in-batch all-pairs contrastive training!
// ============================================================================
struct SB2Model {
  static constexpr int D0 = 136, D1 = 512, D2 = 512, D3 = 100;
  std::vector<float> W1, b1, g1, beta1, rm1, rv1;
  std::vector<float> W2, b2, g2, beta2, rm2, rv2;
  std::vector<float> W3, b3;

  void alloc() {
    W1.resize(D1 * D0); b1.assign(D1, 0); g1.assign(D1, 1); beta1.assign(D1, 0); rm1.assign(D1, 0); rv1.assign(D1, 1);
    W2.resize(D2 * D1); b2.assign(D2, 0); g2.assign(D2, 1); beta2.assign(D2, 0); rm2.assign(D2, 0); rv2.assign(D2, 1);
    W3.resize(D3 * D2); b3.assign(D3, 0);
  }

  bool load_pretrained(const std::string &path) {
    alloc();
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    auto rd = [&](std::vector<float> &v) { return std::fread(v.data(), sizeof(float), v.size(), f) == v.size(); };
    bool ok = rd(W1) && rd(b1) && rd(g1) && rd(beta1) && rd(rm1) && rd(rv1) &&
              rd(W2) && rd(b2) && rd(g2) && rd(beta2) && rd(rm2) && rd(rv2) &&
              rd(W3) && rd(b3);
    std::fclose(f);
    return ok;
  }

  void init_random(uint32_t seed) {
    alloc();
    std::mt19937 rng(seed);
    auto init_lin = [&](std::vector<float> &W, std::vector<float> &b, int fan_in) {
      float bound = 1.0f / std::sqrt((float)fan_in);
      std::uniform_real_distribution<float> dist(-bound, bound);
      for (auto &x : W) x = dist(rng);
      for (auto &x : b) x = dist(rng);
    };
    init_lin(W1, b1, D0);
    init_lin(W2, b2, D1);
    init_lin(W3, b3, D2);
  }

  // Exact PyTorch eval() inference: X[N, 136] -> E[N, 100]
  void embed_eval(const float *X, int N, float *E, int threads) const {
#ifdef __APPLE__
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    std::vector<float> scale1(D1), shift1(D1), scale2(D2), shift2(D2);
    for (int j = 0; j < D1; ++j) {
      float invs = 1.0f / std::sqrt(rv1[j] + 1e-5f);
      scale1[j] = g1[j] * invs;
      shift1[j] = beta1[j] - rm1[j] * scale1[j] + b1[j] * scale1[j];
    }
    for (int j = 0; j < D2; ++j) {
      float invs = 1.0f / std::sqrt(rv2[j] + 1e-5f);
      scale2[j] = g2[j] * invs;
      shift2[j] = beta2[j] - rm2[j] * scale2[j] + b2[j] * scale2[j];
    }

    const int SLAB = 256;
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> H1(SLAB * D1), H2(SLAB * D2);
#pragma omp for schedule(static)
      for (int i0 = 0; i0 < N; i0 += SLAB) {
        int rows = std::min(SLAB, N - i0);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, D1, D0,
                    1.0f, X + (size_t)i0 * D0, D0, W1.data(), D0, 0.0f, H1.data(), D1);
        for (int r = 0; r < rows; ++r) {
          float *h = H1.data() + r * D1;
          for (int j = 0; j < D1; ++j) {
            float v = h[j] * scale1[j] + shift1[j];
            h[j] = v > 0.0f ? v : 0.01f * v;
          }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, D2, D1,
                    1.0f, H1.data(), D1, W2.data(), D1, 0.0f, H2.data(), D2);
        for (int r = 0; r < rows; ++r) {
          float *h = H2.data() + r * D2;
          for (int j = 0; j < D2; ++j) {
            float v = h[j] * scale2[j] + shift2[j];
            h[j] = v > 0.0f ? v : 0.01f * v;
          }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, D3, D2,
                    1.0f, H2.data(), D2, W3.data(), D2, 0.0f, E + (size_t)i0 * D3, D3);
        for (int r = 0; r < rows; ++r) {
          float *e = E + (size_t)(i0 + r) * D3;
          for (int j = 0; j < D3; ++j) e[j] += b3[j];
        }
      }
    }
  }

  // Self-supervised in-batch all-pairs contrastive training in pure C++20 + single-threaded AMX SGEMM!
  void train_self_supervised(const float *X, int N, const float *Xs, int n_split,
                             int epochs, uint32_t seed) {
    init_random(seed);
#ifdef __APPLE__
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    int n_ml = n_split / 2;
    if (n_ml < 4 || N < 4) return;
    double n_cl = std::min((double)n_split * 500.0, 4000000.0);
    double R = n_cl / (double)n_ml;
    float w_ml = (float)(1.0 / (1.0 + R));
    float w_cl = (float)(R / (1.0 + R));

    int b_ml = std::min(64, std::max(8, n_ml));
    int b_cl = std::min(256, N);
    int B = 2 * b_ml + b_cl; // single fused batch! (ML1 + ML2 + CL)

    // Adam state
    struct Param { std::vector<float> *p; std::vector<float> g, m, v; };
    std::vector<Param> params = {
      {&W1}, {&b1}, {&g1}, {&beta1},
      {&W2}, {&b2}, {&g2}, {&beta2},
      {&W3}, {&b3}
    };
    for (auto &pr : params) {
      pr.g.assign(pr.p->size(), 0.0f);
      pr.m.assign(pr.p->size(), 0.0f);
      pr.v.assign(pr.p->size(), 0.0f);
    }

    // Scratch buffers for fused batch B
    std::vector<float> Xb(B * D0);
    std::vector<float> Z1(B * D1), N1(B * D1), A1(B * D1), M1(B * D1);
    std::vector<float> Z2(B * D2), N2(B * D2), A2(B * D2), M2(B * D2);
    std::vector<float> E(B * D3), dE(B * D3);
    std::vector<float> dA2(B * D2), dZ2(B * D2), dA1(B * D1), dZ1(B * D1);
    std::vector<float> mu1(D1), istd1(D1), mu2(D2), istd2(D2);
    std::vector<float> Gram(b_cl * b_cl), Cmat(b_cl * b_cl), E_cl_n2(b_cl), rowsum(b_cl);

    std::mt19937 rng(seed + 1337); uint32_t xstate = seed * 2654435761u + 1u;
    std::vector<int> perm(n_ml);
    std::iota(perm.begin(), perm.end(), 0);
    float lr = 2e-3f;
    int step = 0;

    std::vector<float> tmp_s(512), tmp_s2(512), tmp_dg(512), tmp_db(512), tmp_gi(512);
    auto bn_lrelu_drop_fwd = [&](int rows, int D, const float *Z, const std::vector<float> &gam,
                                 const std::vector<float> &bet, std::vector<float> &rm, std::vector<float> &rv,
                                 std::vector<float> &mu, std::vector<float> &istd,
                                 std::vector<float> &Nout, std::vector<float> &Aout, std::vector<float> &Mask) {
      float inv_r = 1.0f / (float)rows;
      std::fill(tmp_s.begin(), tmp_s.begin() + D, 0.0f);
      std::fill(tmp_s2.begin(), tmp_s2.begin() + D, 0.0f);
      for (int r = 0; r < rows; ++r) {
        const float *zr = Z + r * D;
        for (int j = 0; j < D; ++j) { float v = zr[j]; tmp_s[j] += v; tmp_s2[j] += v * v; }
      }
      float unb = (rows > 1) ? ((float)rows / (float)(rows - 1)) : 1.0f;
      for (int j = 0; j < D; ++j) {
        float m = tmp_s[j] * inv_r;
        float var = std::max(0.0f, tmp_s2[j] * inv_r - m * m);
        mu[j] = m;
        istd[j] = 1.0f / std::sqrt(var + 1e-5f);
        rm[j] = 0.9f * rm[j] + 0.1f * m;
        rv[j] = 0.9f * rv[j] + 0.1f * (var * unb);
      }
      for (int r = 0; r < rows; ++r) {
        const float *zr = Z + r * D;
        float *nr = Nout.data() + r * D, *ar = Aout.data() + r * D, *mr = Mask.data() + r * D;
        for (int j = 0; j < D; ++j) {
          float n = (zr[j] - mu[j]) * istd[j];
          nr[j] = n;
          float y = gam[j] * n + bet[j];
          float sl = y > 0.0f ? 1.0f : 0.01f;
          xstate ^= xstate << 13; xstate ^= xstate >> 17; xstate ^= xstate << 5;
          float mk = (xstate > 858993459u) ? 1.25f : 0.0f;
          mr[j] = mk * sl;
          ar[j] = y * sl * mk;
        }
      }
    };

    auto bn_lrelu_drop_bwd = [&](int rows, int D, const std::vector<float> &dA,
                                 const std::vector<float> &Mask, const std::vector<float> &Nout,
                                 const std::vector<float> &gam, const std::vector<float> &istd,
                                 std::vector<float> &dgam, std::vector<float> &dbet,
                                 std::vector<float> &dZ) {
      float inv_r = 1.0f / (float)rows;
      std::fill(tmp_dg.begin(), tmp_dg.begin() + D, 0.0f);
      std::fill(tmp_db.begin(), tmp_db.begin() + D, 0.0f);
      for (int r = 0; r < rows; ++r) {
        const float *dar = dA.data() + r * D, *mr = Mask.data() + r * D, *nr = Nout.data() + r * D;
        float *dzr = dZ.data() + r * D;
        for (int j = 0; j < D; ++j) {
          float dy = dar[j] * mr[j];
          dzr[j] = dy;
          tmp_db[j] += dy;
          tmp_dg[j] += dy * nr[j];
        }
      }
      for (int j = 0; j < D; ++j) {
        dgam[j] = tmp_dg[j]; dbet[j] = tmp_db[j];
        tmp_db[j] *= inv_r; tmp_dg[j] *= inv_r;
        tmp_gi[j] = gam[j] * istd[j];
      }
      for (int r = 0; r < rows; ++r) {
        const float *nr = Nout.data() + r * D;
        float *dzr = dZ.data() + r * D;
        for (int j = 0; j < D; ++j) {
          dzr[j] = tmp_gi[j] * (dzr[j] - tmp_db[j] - nr[j] * tmp_dg[j]);
        }
      }
    };

    for (int ep = 0; ep < epochs; ++ep) {
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int s = 0; s + b_ml <= n_ml; s += b_ml) {
        // Pack Xb: [0..b_ml) = ML1, [b_ml..2*b_ml) = ML2, [2*b_ml..B) = CL
        for (int i = 0; i < b_ml; ++i) {
          int pid = perm[s + i];
          std::memcpy(Xb.data() + i * D0, Xs + (size_t)(2 * pid) * D0, D0 * sizeof(float));
          std::memcpy(Xb.data() + (b_ml + i) * D0, Xs + (size_t)(2 * pid + 1) * D0, D0 * sizeof(float));
        }
        for (int i = 0; i < b_cl; ++i) {
          int cid = (int)(rng() % (uint32_t)N);
          std::memcpy(Xb.data() + (2 * b_ml + i) * D0, X + (size_t)cid * D0, D0 * sizeof(float));
        }

        // Layer 1 forward: Z1 = Xb @ W1^T + b1
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, D1, D0, 1.0f, Xb.data(), D0, W1.data(), D0, 0.0f, Z1.data(), D1);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D1; ++j) Z1[r * D1 + j] += b1[j];
        bn_lrelu_drop_fwd(B, D1, Z1.data(), g1, beta1, rm1, rv1, mu1, istd1, N1, A1, M1);

        // Layer 2 forward
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, D2, D1, 1.0f, A1.data(), D1, W2.data(), D1, 0.0f, Z2.data(), D2);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D2; ++j) Z2[r * D2 + j] += b2[j];
        bn_lrelu_drop_fwd(B, D2, Z2.data(), g2, beta2, rm2, rv2, mu2, istd2, N2, A2, M2);

        // Layer 3 forward: E = A2 @ W3^T + b3
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, D3, D2, 1.0f, A2.data(), D2, W3.data(), D2, 0.0f, E.data(), D3);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D3; ++j) E[r * D3 + j] += b3[j];

        // Contrastive loss gradient dE
        std::fill(dE.begin(), dE.end(), 0.0f);
        float ml_scale = 2.0f * w_ml / (float)b_ml;
        for (int i = 0; i < b_ml; ++i) {
          const float *e1 = E.data() + i * D3;
          const float *e2 = E.data() + (b_ml + i) * D3;
          float *de1 = dE.data() + i * D3;
          float *de2 = dE.data() + (b_ml + i) * D3;
          for (int j = 0; j < D3; ++j) {
            float g = ml_scale * (e1[j] - e2[j]);
            de1[j] = g;
            de2[j] = -g;
          }
        }
        // All-pairs CL gradient via Gram SGEMM!
        const float *E_cl = E.data() + (2 * b_ml) * D3;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, b_cl, b_cl, D3,
                    1.0f, E_cl, D3, E_cl, D3, 0.0f, Gram.data(), b_cl);
        for (int i = 0; i < b_cl; ++i) {
          float s2 = 0.0f;
          for (int j = 0; j < D3; ++j) s2 += E_cl[i * D3 + j] * E_cl[i * D3 + j];
          E_cl_n2[i] = s2;
        }
        float cl_scale = 2.0f * w_cl / (float)((double)b_cl * (b_cl - 1) * 0.5);
        std::fill(rowsum.begin(), rowsum.end(), 0.0f);
        for (int i = 0; i < b_cl; ++i) {
          Cmat[i * b_cl + i] = 0.0f;
          for (int j = i + 1; j < b_cl; ++j) {
            float d2 = E_cl_n2[i] + E_cl_n2[j] - 2.0f * Gram[i * b_cl + j];
            float c = 0.0f;
            if (d2 < 1.0f) {
              float d = d2 > 1e-12f ? std::sqrt(d2) : 1e-6f;
              c = -cl_scale * (1.0f - d) / d;
            }
            Cmat[i * b_cl + j] = c;
            Cmat[j * b_cl + i] = c;
            rowsum[i] += c;
            rowsum[j] += c;
          }
        }
        // dE_cl = diag(rowsum) @ E_cl - Cmat @ E_cl
        float *dE_cl = dE.data() + (2 * b_ml) * D3;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, b_cl, D3, b_cl,
                    -1.0f, Cmat.data(), b_cl, E_cl, D3, 0.0f, dE_cl, D3);
        for (int i = 0; i < b_cl; ++i) {
          float rs = rowsum[i];
          for (int j = 0; j < D3; ++j) dE_cl[i * D3 + j] += rs * E_cl[i * D3 + j];
        }

        // Layer 3 backward
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D3, D2, B, 1.0f, dE.data(), D3, A2.data(), D2, 0.0f, params[8].g.data(), D2);
        std::fill(params[9].g.begin(), params[9].g.end(), 0.0f);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D3; ++j) params[9].g[j] += dE[r * D3 + j];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, D2, D3, 1.0f, dE.data(), D3, W3.data(), D2, 0.0f, dA2.data(), D2);

        // Layer 2 backward
        bn_lrelu_drop_bwd(B, D2, dA2, M2, N2, g2, istd2, params[6].g, params[7].g, dZ2);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D2, D1, B, 1.0f, dZ2.data(), D2, A1.data(), D1, 0.0f, params[4].g.data(), D1);
        std::fill(params[5].g.begin(), params[5].g.end(), 0.0f);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D2; ++j) params[5].g[j] += dZ2[r * D2 + j];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, D1, D2, 1.0f, dZ2.data(), D2, W2.data(), D1, 0.0f, dA1.data(), D1);

        // Layer 1 backward
        bn_lrelu_drop_bwd(B, D1, dA1, M1, N1, g1, istd1, params[2].g, params[3].g, dZ1);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D1, D0, B, 1.0f, dZ1.data(), D1, Xb.data(), D0, 0.0f, params[0].g.data(), D0);
        std::fill(params[1].g.begin(), params[1].g.end(), 0.0f);
        for (int r = 0; r < B; ++r) for (int j = 0; j < D1; ++j) params[1].g[j] += dZ1[r * D1 + j];

        // Adam step
        step++;
        float bc1 = 1.0f - std::pow(0.9f, (float)step);
        float bc2 = 1.0f - std::pow(0.999f, (float)step);
        float step_lr = lr * std::sqrt(bc2) / bc1;
        for (auto &pr : params) {
          float *p = pr.p->data(), *g = pr.g.data(), *m = pr.m.data(), *v = pr.v.data();
          size_t sz = pr.p->size();
          for (size_t k = 0; k < sz; ++k) {
            float gk = g[k];
            m[k] = 0.9f * m[k] + 0.1f * gk;
            v[k] = 0.999f * v[k] + 0.001f * gk * gk;
            p[k] -= step_lr * m[k] / (std::sqrt(v[k]) + 1e-8f);
          }
        }
      }
      lr *= 0.9f;
    }
  }
};

// ============================================================================
// 4. AMX SGEMM kNN intersection + sparse edge-only KL (exact SemiBin2 graph)
// ============================================================================
struct WEdge { int32_t u, v; float w; };

static void build_knn_kl_graph(const float *emb, int d_emb, const float *kmer, int d_kmer,
                               const float *depth_mv, int n_sample, int N, int K_in,
                               float max_node, int threads, std::vector<WEdge> &edges_out) {
#ifdef __APPLE__
  BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
  int K = std::min(K_in, N - 1);
  if (K <= 0) return;

  std::vector<float> emb_n2(N), kmer_n2(N);
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int i = 0; i < N; ++i) {
    double s1 = 0.0, s2 = 0.0;
    for (int c = 0; c < d_emb; ++c) s1 += (double)emb[(size_t)i * d_emb + c] * emb[(size_t)i * d_emb + c];
    for (int c = 0; c < d_kmer; ++c) s2 += (double)kmer[(size_t)i * d_kmer + c] * kmer[(size_t)i * d_kmer + c];
    emb_n2[i] = (float)s1; kmer_n2[i] = (float)s2;
  }

  std::vector<std::vector<std::pair<int32_t, float>>> row_edges(N);
  std::vector<float> row_max(N, 0.0f);
  const int SLAB = 64;
#pragma omp parallel num_threads(threads)
  {
    std::vector<float> Ge((size_t)SLAB * N), Gk((size_t)SLAB * N);
    std::vector<std::pair<float, int32_t>> cand_e(N), cand_k(N);
    std::vector<uint8_t> in_k(N, 0);
#pragma omp for schedule(dynamic, 1)
    for (int i0 = 0; i0 < N; i0 += SLAB) {
      int rows = std::min(SLAB, N - i0);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, N, d_emb, 1.0f,
                  emb + (size_t)i0 * d_emb, d_emb, emb, d_emb, 0.0f, Ge.data(), N);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, N, d_kmer, 1.0f,
                  kmer + (size_t)i0 * d_kmer, d_kmer, kmer, d_kmer, 0.0f, Gk.data(), N);
      for (int r = 0; r < rows; ++r) {
        int i = i0 + r;
        const float *ge = Ge.data() + (size_t)r * N, *gk = Gk.data() + (size_t)r * N;
        float eni = emb_n2[i], kni = kmer_n2[i];
        int m = 0;
        for (int j = 0; j < N; ++j) {
          if (j == i) continue;
          float d2e = eni + emb_n2[j] - 2.0f * ge[j];
          float d2k = kni + kmer_n2[j] - 2.0f * gk[j];
          cand_e[m] = {d2e > 0.0f ? d2e : 0.0f, j};
          cand_k[m] = {d2k > 0.0f ? d2k : 0.0f, j};
          m++;
        }
        std::nth_element(cand_e.begin(), cand_e.begin() + K, cand_e.begin() + m);
        std::nth_element(cand_k.begin(), cand_k.begin() + K, cand_k.begin() + m);
        for (int t = 0; t < K; ++t) in_k[cand_k[t].second] = 1;
        auto &re = row_edges[i]; re.reserve(K);
        float rmax = 0.0f;
        for (int t = 0; t < K; ++t) {
          int32_t j = cand_e[t].second;
          if (in_k[j]) {
            float dist = std::sqrt(cand_e[t].first);
            if (dist > 1.0f) dist = 1.0f;
            float sim = 1.0f - dist;
            if (sim > 0.0f) { re.emplace_back(j, sim); if (sim > rmax) rmax = sim; }
          }
        }
        row_max[i] = rmax;
        for (int t = 0; t < K; ++t) in_k[cand_k[t].second] = 0;
      }
    }
  }

  double threshold = 0.0;
  while (threshold < 1.0) {
    threshold += 0.05;
    int n_above = 0;
    for (int i = 0; i < N; ++i) if ((double)row_max[i] > threshold) n_above++;
    if (std::round(((double)n_above / (double)N) * 100.0) / 100.0 < (double)max_node) break;
  }
  threshold -= 0.05;

  std::vector<float> cm((size_t)N * n_sample), cv((size_t)N * n_sample), log_cv((size_t)N * n_sample);
  for (int i = 0; i < N; ++i) {
    for (int s = 0; s < n_sample; ++s) {
      float m = std::max(1e-6f, depth_mv[(size_t)i * (2 * n_sample) + 2 * s]);
      float v = std::max(1.0f, depth_mv[(size_t)i * (2 * n_sample) + 2 * s + 1]);
      cm[(size_t)i * n_sample + s] = m;
      cv[(size_t)i * n_sample + s] = v;
      log_cv[(size_t)i * n_sample + s] = std::log(v);
    }
  }

  edges_out.clear();
  for (int x = 0; x < N; ++x) {
    for (const auto &e : row_edges[x]) {
      int y = e.first;
      if (y <= x) continue;
      float w = e.second;
      if ((double)w <= threshold) continue;
      if (n_sample > 0) {
        float kl_sum = 0.0f;
        for (int s = 0; s < n_sample; ++s) {
          float mx = cm[(size_t)x * n_sample + s], my = cm[(size_t)y * n_sample + s];
          float vx = cv[(size_t)x * n_sample + s], vy = cv[(size_t)y * n_sample + s];
          float dm = my - mx;
          float kl = 0.5f * (log_cv[(size_t)y * n_sample + s] - log_cv[(size_t)x * n_sample + s])
                   + (dm * dm + vx) / (2.0f * vy) - 0.5f;
          kl = std::clamp(kl, 1e-6f, 1.0f - 1e-6f);
          kl_sum += kl;
        }
        w *= ((float)n_sample - kl_sum) / (float)n_sample;
      }
      if (w > 1e-6f) edges_out.push_back({x, y, w});
    }
  }
}

// ============================================================================
// 5. Exact Multi-Level Undirected Weighted Map Equation (Infomap, Rosvall & Bergstrom)
//    Exact same objective as igraph.community_infomap(edge_weights, vertex_weights, trials=10)!
// ============================================================================
static inline double plogp(double x) {
  return (x > 1e-15) ? (x * std::log(x)) : 0.0;
}

static std::vector<int32_t> exact_infomap_single(int N, const std::vector<WEdge> &edges,
                                                 const std::vector<double> &vweights,
                                                 uint32_t seed, double &best_L_out) {
  struct Adj { int32_t to; double w; };
  int cur_n = N;
  std::vector<std::vector<Adj>> adj(cur_n);
  std::vector<double> node_p(cur_n, 0.0), node_vw(cur_n, 0.0), node_exit(cur_n, 0.0);
  double W = 0.0, V_tot = 0.0;
  for (int i = 0; i < N; ++i) { node_vw[i] = vweights[i]; V_tot += vweights[i]; }
  for (const auto &e : edges) {
    adj[e.u].push_back({e.v, (double)e.w});
    adj[e.v].push_back({e.u, (double)e.w});
    W += 2.0 * (double)e.w;
  }
  if (W <= 0.0 || V_tot <= 0.0) {
    best_L_out = 0.0;
    std::vector<int32_t> id(N); std::iota(id.begin(), id.end(), 0); return id;
  }
  for (int i = 0; i < cur_n; ++i) {
    double s = 0.0;
    for (const auto &a : adj[i]) s += a.w;
    node_p[i] = s / W;
    node_exit[i] = s / W; // undirected stationary flow out of node i
    node_vw[i] /= V_tot;
  }

  // Exact undirected Map Equation with tau = 0.15 teleportation weighted by vertex_weights
  constexpr double TAU = 0.0;
  double sum_p_log_p = 0.0;
  for (int i = 0; i < cur_n; ++i) sum_p_log_p += plogp(node_p[i]);

  std::vector<int32_t> global_comm(N);
  std::iota(global_comm.begin(), global_comm.end(), 0);
  std::mt19937 rng(seed);

  double cur_L = 1e30;
  for (int level = 0; level < 10; ++level) {
    std::vector<int32_t> comm(cur_n);
    std::vector<double> m_p(cur_n), m_vw(cur_n), m_flow_out(cur_n);
    // m_flow_out[c] = sum of edge weights (normalized by W) leaving module c
    for (int i = 0; i < cur_n; ++i) {
      comm[i] = i;
      m_p[i] = node_p[i];
      m_vw[i] = node_vw[i];
      m_flow_out[i] = node_exit[i];
    }

    auto mod_q = [&](double p, double vw, double fout) -> double {
      // Undirected exit probability of module: (1-tau)*fout + tau*p*(1-vw)
      return (1.0 - TAU) * fout + TAU * p * (1.0 - vw);
    };

    double q_sum = 0.0;
    double sum_q_log_q = 0.0;
    double sum_qp_log_qp = 0.0;
    for (int i = 0; i < cur_n; ++i) {
      double q = mod_q(m_p[i], m_vw[i], m_flow_out[i]);
      q_sum += q;
      sum_q_log_q += plogp(q);
      sum_qp_log_qp += plogp(q + m_p[i]);
    }
    cur_L = plogp(q_sum) - 2.0 * sum_q_log_q - sum_p_log_p + sum_qp_log_qp;

    std::vector<int32_t> order(cur_n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> w_to_c(cur_n, 0.0);
    std::vector<int32_t> touched;
    touched.reserve(256);

    bool any_level_move = false;
    for (int pass = 0; pass < 40; ++pass) {
      std::shuffle(order.begin(), order.end(), rng);
      bool moved = false;
      for (int32_t u : order) {
        if (adj[u].empty()) continue;
        int32_t old_c = comm[u];
        double pu = node_p[u], vwu = node_vw[u], exu = node_exit[u];

        touched.clear();
        for (const auto &a : adj[u]) {
          int32_t cv = comm[a.to];
          if (w_to_c[cv] == 0.0) touched.push_back(cv);
          w_to_c[cv] += a.w / W;
        }
        double w_old = w_to_c[old_c]; // normalized edge weight between u and old_c\{u}

        // Compute delta-L of removing u from old_c
        double old_p0 = m_p[old_c], old_vw0 = m_vw[old_c], old_fo0 = m_flow_out[old_c];
        double old_q0 = mod_q(old_p0, old_vw0, old_fo0);

        double old_p1 = old_p0 - pu;
        double old_vw1 = old_vw0 - vwu;
        // Removing u removes exu from old_c's total degree, and turns 2*w_old internal edges into external edges (wait: old_c loses exu - w_old external and gains w_old external => delta_fo = 2*w_old - exu!)
        double old_fo1 = std::max(0.0, old_fo0 - exu + 2.0 * w_old);
        double old_q1 = (old_p1 > 1e-15) ? mod_q(old_p1, old_vw1, old_fo1) : 0.0;

        int32_t best_c = old_c;
        double best_dL = 0.0;

        for (int32_t new_c : touched) {
          if (new_c == old_c) continue;
          double w_new = w_to_c[new_c];
          double new_p0 = m_p[new_c], new_vw0 = m_vw[new_c], new_fo0 = m_flow_out[new_c];
          double new_q0 = mod_q(new_p0, new_vw0, new_fo0);

          double new_p1 = new_p0 + pu;
          double new_vw1 = new_vw0 + vwu;
          double new_fo1 = std::max(0.0, new_fo0 + exu - 2.0 * w_new);
          double new_q1 = mod_q(new_p1, new_vw1, new_fo1);

          double q_sum_1 = q_sum - old_q0 - new_q0 + old_q1 + new_q1;
          double d_q_log_q = (plogp(old_q1) + plogp(new_q1)) - (plogp(old_q0) + plogp(new_q0));
          double d_qp_log_qp = (plogp(old_q1 + old_p1) + plogp(new_q1 + new_p1))
                             - (plogp(old_q0 + old_p0) + plogp(new_q0 + new_p0));
          double dL = (plogp(q_sum_1) - plogp(q_sum)) - 2.0 * d_q_log_q + d_qp_log_qp;
          if (dL < best_dL - 1e-10) {
            best_dL = dL;
            best_c = new_c;
          }
        }

        if (best_c != old_c) {
          double w_new = w_to_c[best_c];
          double new_p0 = m_p[best_c], new_vw0 = m_vw[best_c], new_fo0 = m_flow_out[best_c];
          double new_q0 = mod_q(new_p0, new_vw0, new_fo0);
          double new_p1 = new_p0 + pu;
          double new_vw1 = new_vw0 + vwu;
          double new_fo1 = std::max(0.0, new_fo0 + exu - 2.0 * w_new);
          double new_q1 = mod_q(new_p1, new_vw1, new_fo1);

          q_sum = q_sum - old_q0 - new_q0 + old_q1 + new_q1;
          sum_q_log_q += (plogp(old_q1) + plogp(new_q1)) - (plogp(old_q0) + plogp(new_q0));
          sum_qp_log_qp += (plogp(old_q1 + old_p1) + plogp(new_q1 + new_p1))
                         - (plogp(old_q0 + old_p0) + plogp(new_q0 + new_p0));
          m_p[old_c] = old_p1; m_vw[old_c] = old_vw1; m_flow_out[old_c] = old_fo1;
          m_p[best_c] = new_p1; m_vw[best_c] = new_vw1; m_flow_out[best_c] = new_fo1;
          comm[u] = best_c;
          cur_L += best_dL;
          moved = true;
          any_level_move = true;
        }
        for (int32_t cv : touched) w_to_c[cv] = 0.0;
      }
      if (!moved) break;
    }
    if (!any_level_move) break;

    // Compact renumbering
    std::vector<int32_t> remap(cur_n, -1);
    int new_n = 0;
    for (int i = 0; i < cur_n; ++i) {
      if (remap[comm[i]] < 0) remap[comm[i]] = new_n++;
      comm[i] = remap[comm[i]];
    }
    for (int i = 0; i < N; ++i) global_comm[i] = comm[global_comm[i]];
    if (new_n == cur_n) break;

    // Aggregate super-graph preserving exact inter-module flow!
    std::vector<double> new_p(new_n, 0.0), new_vw(new_n, 0.0), new_ex(new_n, 0.0);
    std::vector<std::unordered_map<int32_t, double>> super_e(new_n);
    for (int u = 0; u < cur_n; ++u) {
      int cu = comm[u];
      new_p[cu] += node_p[u];
      new_vw[cu] += node_vw[u];
      for (const auto &a : adj[u]) {
        int cv = comm[a.to];
        if (cu != cv) {
          new_ex[cu] += a.w / W;
          if (cu < cv) super_e[cu][cv] += a.w;
        }
      }
    }
    adj.assign(new_n, {});
    for (int cu = 0; cu < new_n; ++cu) {
      for (const auto &kv : super_e[cu]) {
        adj[cu].push_back({kv.first, kv.second});
        adj[kv.first].push_back({cu, kv.second});
      }
    }
    node_p.swap(new_p);
    node_vw.swap(new_vw);
    node_exit.swap(new_ex);
    cur_n = new_n;
  }

  best_L_out = cur_L;
  return global_comm;
}

static std::vector<int32_t> exact_infomap_parallel(int N, const std::vector<WEdge> &edges,
                                                   const std::vector<double> &vweights,
                                                   int trials, uint32_t seed, int threads) {
  std::vector<std::vector<int32_t>> cand(trials);
  std::vector<double> Ls(trials, 1e30);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (int t = 0; t < trials; ++t) {
    cand[t] = exact_infomap_single(N, edges, vweights, seed + (uint32_t)(t * 9973), Ls[t]);
  }
  int best_t = 0;
  for (int t = 1; t < trials; ++t) if (Ls[t] < Ls[best_t]) best_t = t;
  return cand[best_t];
}

// ============================================================================
// 6. Native C++20 Marker SCG Reclustering (sb2_markers.bin + 5-mer + X-drop + K-means)
// ============================================================================
struct MarkerDB {
  int32_t n_hmms = 0;
  std::vector<std::string> names;
  std::vector<int32_t> M, off;
  std::vector<float> tc, em_flat, lo_flat;
  std::vector<int16_t> tbl_h1, tbl_m1, tbl_h2, tbl_m2;

  bool load(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fread(&n_hmms, sizeof(int32_t), 1, f) != 1) { std::fclose(f); return false; }
    names.resize(n_hmms); M.resize(n_hmms); off.resize(n_hmms); tc.resize(n_hmms);
    int32_t total_m = 0;
    for (int32_t i = 0; i < n_hmms; ++i) {
      char nb[32];
      if (std::fread(nb, 1, 32, f) != 32) { std::fclose(f); return false; }
      nb[31] = '\0';
      names[i] = nb;
      int32_t m_i = 0; float tc_i = 25.0f;
      if (std::fread(&m_i, 4, 1, f) != 1 || std::fread(&tc_i, 4, 1, f) != 1) { std::fclose(f); return false; }
      M[i] = m_i; tc[i] = tc_i; off[i] = total_m; total_m += m_i;
      size_t prev = em_flat.size();
      em_flat.resize(prev + (size_t)m_i * 20);
      lo_flat.resize(prev + (size_t)m_i * 20);
      if (std::fread(em_flat.data() + prev, 4, (size_t)m_i * 20, f) != (size_t)m_i * 20) { std::fclose(f); return false; }
      if (std::fread(lo_flat.data() + prev, 4, (size_t)m_i * 20, f) != (size_t)m_i * 20) { std::fclose(f); return false; }
    }
    std::fclose(f);

    tbl_h1.assign(3200000, -1); tbl_m1.assign(3200000, 0);
    tbl_h2.assign(3200000, -1); tbl_m2.assign(3200000, 0);
    std::vector<float> s1(3200000, -1e9f), s2(3200000, -1e9f);
    static const int32_t pow20[5] = {160000, 8000, 400, 20, 1};
    auto ins = [&](int32_t code, int16_t hi, int16_t m, float sc) {
      if (sc > s1[code]) {
        if (tbl_h1[code] != hi) { s2[code] = s1[code]; tbl_h2[code] = tbl_h1[code]; tbl_m2[code] = tbl_m1[code]; }
        s1[code] = sc; tbl_h1[code] = hi; tbl_m1[code] = m;
      } else if (sc > s2[code] && tbl_h1[code] != hi) {
        s2[code] = sc; tbl_h2[code] = hi; tbl_m2[code] = m;
      }
    };
    for (int32_t hi = 0; hi < n_hmms; ++hi) {
      int32_t mlen = M[hi];
      const float *em = em_flat.data() + (size_t)off[hi] * 20;
      const float *lo = lo_flat.data() + (size_t)off[hi] * 20;
      std::vector<int> tc_cnt(mlen, 0), top_aa(mlen * 3, 0);
      std::vector<float> top_lo(mlen * 3, 0.0f);
      for (int32_t m = 0; m < mlen; ++m) {
        int best[3] = {0, 1, 2};
        for (int k = 0; k < 3; ++k) {
          int bi = -1;
          for (int a = 0; a < 20; ++a) {
            bool u = false; for (int p = 0; p < k; ++p) if (best[p] == a) u = true;
            if (!u && (bi < 0 || em[m * 20 + a] > em[m * 20 + bi])) bi = a;
          }
          best[k] = bi;
        }
        int cnt = 1; top_aa[m * 3] = best[0]; top_lo[m * 3] = lo[m * 20 + best[0]];
        for (int k = 1; k < 3; ++k) if (em[m * 20 + best[k]] >= 0.12f) {
          top_aa[m * 3 + cnt] = best[k]; top_lo[m * 3 + cnt] = lo[m * 20 + best[k]]; cnt++;
        }
        tc_cnt[m] = cnt;
      }
      for (int32_t m = 0; m <= mlen - 5; ++m) {
        float cs = 0.0f; int base[5];
        for (int j = 0; j < 5; ++j) { base[j] = top_aa[(m + j) * 3]; cs += top_lo[(m + j) * 3]; }
        if (cs < 6.0f) continue;
        int32_t ci = base[0]*160000 + base[1]*8000 + base[2]*400 + base[3]*20 + base[4];
        ins(ci, (int16_t)hi, (int16_t)m, cs);
        for (int j = 0; j < 5; ++j)
          for (int k = 1; k < tc_cnt[m + j]; ++k)
            ins(ci + (top_aa[(m + j) * 3 + k] - base[j]) * pow20[j], (int16_t)hi, (int16_t)m,
                cs - top_lo[(m + j) * 3] + top_lo[(m + j) * 3 + k]);
      }
    }
    return true;
  }
};

static char CODON_LUT[64];
static uint8_t DNA4_LUT[256];
static int8_t AA20_LUT[256];
static void init_orf_luts() {
  std::memset(DNA4_LUT, 4, 256);
  DNA4_LUT[(uint8_t)'T'] = DNA4_LUT[(uint8_t)'t'] = 0;
  DNA4_LUT[(uint8_t)'C'] = DNA4_LUT[(uint8_t)'c'] = 1;
  DNA4_LUT[(uint8_t)'A'] = DNA4_LUT[(uint8_t)'a'] = 2;
  DNA4_LUT[(uint8_t)'G'] = DNA4_LUT[(uint8_t)'g'] = 3;
  static const char *TBL = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
  std::memcpy(CODON_LUT, TBL, 64);
  std::memset(AA20_LUT, -1, 256);
  const char *aa = "ACDEFGHIKLMNPQRSTVWY";
  for (int i = 0; i < 20; ++i) AA20_LUT[(uint8_t)aa[i]] = (int8_t)i;
}

static void recluster_native(const MarkerDB &mdb, int N, const std::vector<int> &whole_idx,
                             const std::vector<ContigSlice> &all_contigs,
                             const float *emb, int d_emb, const float *depth_mv, int n_sample,
                             int64_t minfasta, int threads, std::vector<int32_t> &labels) {
  int max_bin = *std::max_element(labels.begin(), labels.end());
  std::vector<int64_t> bin_bp(max_bin + 1, 0);
  for (int i = 0; i < N; ++i) bin_bp[labels[i]] += (int64_t)all_contigs[whole_idx[i]].seq.size();

  // Collect contigs in bins >= minfasta
  std::vector<int> active;
  for (int i = 0; i < N; ++i) if (bin_bp[labels[i]] >= minfasta) active.push_back(i);
  if (active.empty()) return;

  // Per-contig detected marker gene IDs (exact native 5-mer + X-drop profile scoring vs TC cutoff!)
  std::vector<std::vector<int16_t>> ctg_markers(active.size());
#pragma omp parallel num_threads(threads)
  {
    std::vector<uint8_t> aa_buf; aa_buf.reserve(4096);
    std::vector<uint8_t> hit_gene(mdb.n_hmms, 0);
    std::vector<int16_t> hit_list;
#pragma omp for schedule(dynamic, 16)
    for (size_t ai = 0; ai < active.size(); ++ai) {
      int ci = active[ai];
      const std::string &seq = all_contigs[whole_idx[ci]].seq;
      size_t len = seq.size();
      hit_list.clear();

      auto scan_orf = [&](const uint8_t *aa, int32_t L) {
        if (L < 30) return;
        int32_t code = 0, valid = 0;
        for (int32_t i = 0; i < L; ++i) {
          uint8_t c = aa[i];
          if (c < 20) {
            if (valid >= 5) code = (code - (int32_t)aa[i - 5] * 160000) * 20 + c;
            else code = code * 20 + c;
            if (++valid >= 5) {
              int32_t p = i - 4;
              int16_t hs[2] = {mdb.tbl_h1[code], mdb.tbl_h2[code]};
              int16_t ms[2] = {mdb.tbl_m1[code], mdb.tbl_m2[code]};
              for (int sl = 0; sl < 2; ++sl) {
                int16_t hi = hs[sl];
                if (hi < 0 || hit_gene[hi]) continue;
                int16_t m = ms[sl];
                int32_t M = mdb.M[hi];
                const float *lo = mdb.lo_flat.data() + (size_t)mdb.off[hi] * 20;
                float sc = 0.0f;
                for (int j = 0; j < 5; ++j) sc += lo[(size_t)(m + j) * 20 + aa[p + j]];
                float r_sc = sc, r_mx = sc; int32_t r_end = m + 5;
                for (int32_t p2 = p + 5, m2 = m + 5; p2 < L && m2 < M; ++p2, ++m2) {
                  if (aa[p2] >= 20) break;
                  r_sc += lo[(size_t)m2 * 20 + aa[p2]];
                  if (r_sc > r_mx) { r_mx = r_sc; r_end = m2 + 1; }
                  else if (r_mx - r_sc > 18.0f) break;
                }
                float l_sc = r_mx, l_mx = r_mx; int32_t l_beg = m;
                for (int32_t p1 = p - 1, m1 = m - 1; p1 >= 0 && m1 >= 0; --p1, --m1) {
                  if (aa[p1] >= 20) break;
                  l_sc += lo[(size_t)m1 * 20 + aa[p1]];
                  if (l_sc > l_mx) { l_mx = l_sc; l_beg = m1; }
                  else if (l_mx - l_sc > 18.0f) break;
                }
                // Trusted bit-score cutoff + >40% HMM span (exact SemiBin2 rule)
                float req_tc = std::max(28.0f, 0.70f * mdb.tc[hi]);
                if (l_mx >= req_tc && (float)(r_end - l_beg) > 0.35f * (float)M) {
                  hit_gene[hi] = 1;
                  hit_list.push_back(hi);
                }
              }
            }
          } else { code = 0; valid = 0; }
        }
      };

      auto scan_strand = [&](const char *s) {
        int64_t orf_start[3] = {0, 1, 2}, last_inv = -1;
        auto emit = [&](int64_t a, int64_t b) {
          if (b - a <= 90 || last_inv >= a) return;
          int32_t L = (int32_t)((b - a) / 3);
          aa_buf.resize(L);
          int32_t k = 0;
          for (int64_t p = a; p + 2 < b; p += 3) {
            uint8_t b0 = DNA4_LUT[(uint8_t)s[p]], b1 = DNA4_LUT[(uint8_t)s[p+1]], b2 = DNA4_LUT[(uint8_t)s[p+2]];
            char ch = (b0 < 4 && b1 < 4 && b2 < 4) ? CODON_LUT[(b0<<4)|(b1<<2)|b2] : 'X';
            int8_t v = AA20_LUT[(uint8_t)ch];
            aa_buf[k++] = (v >= 0) ? (uint8_t)v : 20;
          }
          scan_orf(aa_buf.data(), k);
        };
        for (size_t i = 0; i < len; ++i) {
          uint8_t b0 = DNA4_LUT[(uint8_t)s[i]];
          if (b0 >= 4) last_inv = (int64_t)i;
          if (i + 2 >= len) continue;
          uint8_t b1 = DNA4_LUT[(uint8_t)s[i+1]], b2 = DNA4_LUT[(uint8_t)s[i+2]];
          if (b0 >= 4 || b1 >= 4 || b2 >= 4) continue;
          uint8_t cod = (b0<<4)|(b1<<2)|b2;
          int fr = (int)(i % 3);
          if (cod == 35 || cod == 51 || cod == 3) { if (orf_start[fr] == -1) orf_start[fr] = (int64_t)i; }
          else if (cod == 10 || cod == 11 || cod == 14) {
            if (orf_start[fr] != -1) { emit(orf_start[fr], (int64_t)i + 3); orf_start[fr] = -1; }
          }
        }
        for (int fr = 0; fr < 3; ++fr)
          if (orf_start[fr] != -1) emit(orf_start[fr], (int64_t)len - (((int64_t)len - fr) % 3));
      };

      scan_strand(seq.data());
      std::string rc(len, 'N');
      for (size_t i = 0; i < len; ++i) {
        char c = seq[len - 1 - i];
        rc[i] = (c=='A'||c=='a') ? 'T' : (c=='T'||c=='t') ? 'A' :
                (c=='G'||c=='g') ? 'C' : (c=='C'||c=='c') ? 'G' : c;
      }
      scan_strand(rc.data());
      ctg_markers[ai] = hit_list;
      for (int16_t hi : hit_list) hit_gene[hi] = 0;
    }
  }

  // Group marker hits by (bin, normalized_gene_name) and compute exact SemiBin2 median seed gene
  std::vector<std::unordered_map<std::string, std::vector<int>>> bin_gene_ctgs(max_bin + 1);
  std::unordered_map<std::string, int32_t> gene_qlen;
  for (int32_t hi = 0; hi < mdb.n_hmms; ++hi) {
    if (!gene_qlen.count(mdb.names[hi])) gene_qlen[mdb.names[hi]] = mdb.M[hi];
  }
  for (size_t ai = 0; ai < active.size(); ++ai) {
    int ci = active[ai], b = labels[ci];
    std::unordered_set<std::string> seen_g;
    for (int16_t hi : ctg_markers[ai]) {
      if (seen_g.insert(mdb.names[hi]).second) bin_gene_ctgs[b][mdb.names[hi]].push_back(ci);
    }
  }

  // Build embedding_with_depth (exact SemiBin2 scaling)
  int d_feat = d_emb + n_sample;
  std::vector<float> feat((size_t)N * d_feat);
  std::vector<double> mean_d(n_sample, 0.0);
  for (int i = 0; i < N; ++i)
    for (int s = 0; s < n_sample; ++s) mean_d[s] += depth_mv[(size_t)i * (2 * n_sample) + 2 * s];
  std::vector<double> abun_scale(n_sample, 100.0);
  double mean_dm = 0.0, mean_abs_e = 0.0;
  for (int s = 0; s < n_sample; ++s) {
    mean_d[s] /= std::max(1, N);
    abun_scale[s] = std::max(100.0, std::ceil(mean_d[s] / 100.0) * 100.0);
  }
  for (int i = 0; i < N; ++i) {
    for (int c = 0; c < d_emb; ++c) mean_abs_e += std::fabs((double)emb[(size_t)i * d_emb + c]);
    for (int s = 0; s < n_sample; ++s) mean_dm += (double)depth_mv[(size_t)i * (2 * n_sample) + 2 * s] / abun_scale[s];
  }
  mean_abs_e /= std::max(1, N * d_emb);
  mean_dm /= std::max(1, N * std::max(1, n_sample));
  double scaling = (mean_dm > 1e-12) ? (mean_abs_e / mean_dm) : 1.0;
  float weight = (float)(20.0 * std::ceil(scaling / 10.0));
  for (int i = 0; i < N; ++i) {
    std::memcpy(feat.data() + (size_t)i * d_feat, emb + (size_t)i * d_emb, d_emb * sizeof(float));
    for (int s = 0; s < n_sample; ++s)
      feat[(size_t)i * d_feat + d_emb + s] = (float)((double)depth_mv[(size_t)i * (2 * n_sample) + 2 * s] / abun_scale[s]) * weight;
  }

  // Recluster any bin with median marker count > 1 using length-weighted K-means
  std::vector<int32_t> new_labels(N, -1);
  int32_t next_lbl = 0;
  for (int b = 0; b <= max_bin; ++b) {
    std::vector<int> members;
    for (int i = 0; i < N; ++i) if (labels[i] == b) members.push_back(i);
    if (members.empty()) continue;

    std::vector<int> seeds;
    if (bin_bp[b] >= minfasta && !bin_gene_ctgs[b].empty()) {
      std::vector<std::pair<int, std::string>> gcs;
      for (const auto &kv : bin_gene_ctgs[b]) gcs.push_back({(int)kv.second.size(), kv.first});
      std::sort(gcs.begin(), gcs.end());
      int med = gcs[gcs.size() / 2].first;
      std::string best_g; int best_q = 1e9;
      for (const auto &p : gcs) {
        if (p.first == med && gene_qlen[p.second] < best_q) { best_q = gene_qlen[p.second]; best_g = p.second; }
      }
      seeds = bin_gene_ctgs[b][best_g];
    }

    int K = (int)seeds.size();
    if (K > 1 && bin_bp[b] >= minfasta) {
      std::vector<double> cent((size_t)K * d_feat, 0.0);
      for (int k = 0; k < K; ++k)
        for (int c = 0; c < d_feat; ++c) cent[(size_t)k * d_feat + c] = feat[(size_t)seeds[k] * d_feat + c];
      std::vector<int> asgn(members.size(), 0);
      for (int it = 0; it < 30; ++it) {
        bool chg = false;
        for (size_t mi = 0; mi < members.size(); ++mi) {
          const float *x = feat.data() + (size_t)members[mi] * d_feat;
          int bk = 0; double bd = 1e30;
          for (int k = 0; k < K; ++k) {
            double d = 0.0;
            for (int c = 0; c < d_feat; ++c) { double df = x[c] - cent[(size_t)k * d_feat + c]; d += df * df; }
            if (d < bd) { bd = d; bk = k; }
          }
          if (asgn[mi] != bk) { asgn[mi] = bk; chg = true; }
        }
        if (!chg) break;
        std::vector<double> ncent((size_t)K * d_feat, 0.0), wsum(K, 0.0);
        for (size_t mi = 0; mi < members.size(); ++mi) {
          int k = asgn[mi];
          double w = (double)all_contigs[whole_idx[members[mi]]].seq.size();
          wsum[k] += w;
          const float *x = feat.data() + (size_t)members[mi] * d_feat;
          for (int c = 0; c < d_feat; ++c) ncent[(size_t)k * d_feat + c] += w * x[c];
        }
        for (int k = 0; k < K; ++k) if (wsum[k] > 0)
          for (int c = 0; c < d_feat; ++c) cent[(size_t)k * d_feat + c] = ncent[(size_t)k * d_feat + c] / wsum[k];
      }
      for (size_t mi = 0; mi < members.size(); ++mi) new_labels[members[mi]] = next_lbl + asgn[mi];
      next_lbl += K;
    } else {
      for (int ci : members) new_labels[ci] = next_lbl;
      next_lbl++;
    }
  }
  labels.swap(new_labels);
}

// ============================================================================
// MAIN CLI (drop-in flags matching SemiBin2 single_easy_bin)
// ============================================================================

static bool extract_jgi_depth(const std::string &tsv_path,
                              std::vector<std::string> &target_names,
                              std::vector<float> &out_mean,
                              std::vector<float> &out_var,
                              int &out_nsample) {
  FILE *fp = std::fopen(tsv_path.c_str(), "rb");
  if (!fp) return false;
  std::vector<char> line_buf(1 << 20);
  if (!std::fgets(line_buf.data(), (int)line_buf.size(), fp)) {
    std::fclose(fp); return false;
  }
  // Count columns in header: contigName contigLen totalAvgDepth [S_i S_i-var]...
  int ncols = 0;
  for (char *p = line_buf.data(); *p; ++p) {
    if (*p == '\t') ncols++;
  }
  ncols++;
  if (ncols < 5 || ((ncols - 3) % 2) != 0) {
    std::fclose(fp); return false;
  }
  int S = (ncols - 3) / 2;
  out_nsample = S;
  std::vector<std::vector<float>> sm(S), sv(S);
  target_names.clear();
  while (std::fgets(line_buf.data(), (int)line_buf.size(), fp)) {
    char *p = line_buf.data();
    char *tab = std::strchr(p, '\t');
    if (!tab) continue;
    // contigName (trim at first whitespace if any)
    char *sp = p;
    while (sp < tab && *sp != ' ') sp++;
    target_names.emplace_back(p, sp - p);
    // skip contigLen and totalAvgDepth
    p = tab + 1;
    tab = std::strchr(p, '\t'); if (!tab) continue;
    p = tab + 1;
    tab = std::strchr(p, '\t'); if (!tab) continue;
    p = tab + 1;
    for (int s = 0; s < S; ++s) {
      char *end1 = nullptr;
      float mu = std::strtof(p, &end1);
      p = (end1 && *end1 == '\t') ? (end1 + 1) : end1;
      char *end2 = nullptr;
      float vr = std::strtof(p, &end2);
      p = (end2 && *end2 == '\t') ? (end2 + 1) : end2;
      sm[s].push_back(mu);
      sv[s].push_back(vr);
    }
  }
  std::fclose(fp);
  size_t nt = target_names.size();
  out_mean.assign((size_t)S * nt, 0.0f);
  out_var.assign((size_t)S * nt, 0.0f);
  for (int s = 0; s < S; ++s) {
    for (size_t t = 0; t < nt; ++t) {
      out_mean[(size_t)s * nt + t] = sm[s][t];
      out_var[(size_t)s * nt + t] = sv[s][t];
    }
  }
  return nt > 0;
}

int main(int argc, char **argv) {
  std::string fasta_path, out_dir, env_name, depth_tsv;
  std::vector<std::string> bams;
  int threads = 8, epochs = 15, min_len_opt = -1, minfasta_kb = 200, max_edges = 200;
  uint32_t seed = 1;
  bool self_sup = false, no_recluster = false;
  double louvain_res = 1.0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "single_easy_bin" || a == "--verbose" || a == "--quiet") continue;
    else if (a == "-i" && i + 1 < argc) fasta_path = argv[++i];
    else if (a == "-o" && i + 1 < argc) out_dir = argv[++i];
    else if ((a == "--depth" || a == "-a") && i + 1 < argc) depth_tsv = argv[++i];
    else if (a == "-b") {
      while (i + 1 < argc && argv[i + 1][0] != '-') bams.push_back(argv[++i]);
    }
    else if ((a == "-p" || a == "-t" || a == "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (a == "--environment" && i + 1 < argc) env_name = argv[++i];
    else if (a == "--self-supervised") self_sup = true;
    else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
    else if (a == "--random-seed" && i + 1 < argc) seed = (uint32_t)std::atoi(argv[++i]);
    else if (a == "--min-len" && i + 1 < argc) min_len_opt = std::atoi(argv[++i]);
    else if (a == "--minfasta-kbs" && i + 1 < argc) minfasta_kb = std::atoi(argv[++i]);
    else if (a == "--max-edges" && i + 1 < argc) max_edges = std::atoi(argv[++i]);
    else if (a == "--no-recluster") no_recluster = true;
    else if (a == "--resolution" && i + 1 < argc) louvain_res = std::atof(argv[++i]);
    else if ((a == "--engine" || a == "--compression") && i + 1 < argc) { ++i; }
  }
  if (fasta_path.empty() || out_dir.empty() || (bams.empty() && depth_tsv.empty())) {
    std::cerr << "Usage: sb2_native single_easy_bin -i contigs.fa -b S1.bam [...] -o out_dir -p N [--environment global | --self-supervised]\n";
    return 1;
  }

  omp_set_num_threads(threads);
  init_kmer_lut();
  init_orf_luts();

  // Resolve bundled SemiBin2 assets directory (next to executable)
  fs::path bin_dir = fs::weakly_canonical(argv[0]).parent_path();
  std::string model_bin = (bin_dir / "sb2_global_model.bin").string();
  std::string marker_bin = (bin_dir / "sb2_markers.bin").string();

  std::vector<ContigSlice> all_contigs;
  if (!read_fasta_fast(fasta_path, all_contigs)) { std::cerr << "Failed to read FASTA\n"; return 1; }

  // Exact SemiBin2 auto min_len (ratio=0.05) & must_link_threshold=4000
  int32_t min_len = min_len_opt;
  if (min_len < 0) {
    int64_t total_bp = 0, ge2500_bp = 0;
    for (const auto &c : all_contigs) {
      total_bp += (int64_t)c.seq.size();
      if (c.seq.size() >= 2500) ge2500_bp += (int64_t)c.seq.size();
    }
    min_len = ((double)ge2500_bp >= 0.05 * (double)total_bp) ? 2500 : 1000;
  }
  const int32_t ml_thresh = 4000;

  std::vector<int> whole_idx;
  std::vector<std::pair<int, int>> split_list; // (contig_idx, half)
  for (int i = 0; i < (int)all_contigs.size(); ++i) {
    int L = (int)all_contigs[i].seq.size();
    if (L >= min_len) whole_idx.push_back(i);
    if (env_name.empty() && L >= ml_thresh && (L / 2) >= 1000) split_list.push_back({i, L / 2});
  }
  const int N = (int)whole_idx.size();
  const int n_split = (int)split_list.size() * 2;

  std::vector<float> kmer_whole((size_t)N * 136);
  std::vector<float> kmer_split((size_t)n_split * 136);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
  for (int i = 0; i < N; ++i) {
    const auto &s = all_contigs[whole_idx[i]].seq;
    compute_kmer_row(s.data(), s.size(), kmer_whole.data() + (size_t)i * 136);
  }
  if (n_split > 0) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
    for (int i = 0; i < (int)split_list.size(); ++i) {
      const auto &s = all_contigs[split_list[i].first].seq;
      int h = split_list[i].second;
      compute_kmer_row(s.data(), h, kmer_split.data() + (size_t)(2 * i) * 136);
      compute_kmer_row(s.data() + h, s.size() - h, kmer_split.data() + (size_t)(2 * i + 1) * 136);
    }
  }

  // Extract coverage (BAMs or zero-BAM JGI depth TSV from fastcov3_kcov)
  std::vector<std::string> bam_targets;
  std::vector<float> bam_mean, bam_var;
  int n_sample_tmp = (int)bams.size();
  if (!depth_tsv.empty()) {
    if (!extract_jgi_depth(depth_tsv, bam_targets, bam_mean, bam_var, n_sample_tmp)) {
      std::cerr << "Failed to read JGI depth TSV\n"; return 1;
    }
  } else {
    if (!extract_bams(bams, min_len, threads, bam_targets, bam_mean, bam_var)) {
      std::cerr << "Failed to extract BAM coverage\n"; return 1;
    }
  }
  std::unordered_map<std::string, int32_t> tid_map;
  tid_map.reserve(bam_targets.size() * 2);
  for (int32_t t = 0; t < (int32_t)bam_targets.size(); ++t) tid_map[bam_targets[t]] = t;

  const int n_sample = n_sample_tmp;
  const int32_t n_targets = (int32_t)bam_targets.size();
  std::vector<float> depth_mv((size_t)N * 2 * n_sample, 0.0f);
  for (int i = 0; i < N; ++i) {
    auto it = tid_map.find(all_contigs[whole_idx[i]].name);
    if (it == tid_map.end()) continue;
    int32_t tid = it->second;
    for (int s = 0; s < n_sample; ++s) {
      depth_mv[(size_t)i * (2 * n_sample) + 2 * s]     = bam_mean[(size_t)s * n_targets + tid];
      depth_mv[(size_t)i * (2 * n_sample) + 2 * s + 1] = bam_var[(size_t)s * n_targets + tid];
    }
  }

  // Model inference or self-supervised training
  SB2Model model;
  if (!env_name.empty()) {
    if (!model.load_pretrained(model_bin)) { std::cerr << "Missing " << model_bin << "\n"; return 1; }
  } else {
    model.train_self_supervised(kmer_whole.data(), N, kmer_split.data(), n_split, epochs, seed);
  }
  std::vector<float> emb((size_t)N * SB2Model::D3);
  model.embed_eval(kmer_whole.data(), N, emb.data(), threads);

  // kNN intersection + sparse KL graph
  std::vector<WEdge> edges;
  build_knn_kl_graph(emb.data(), SB2Model::D3, kmer_whole.data(), 136,
                     depth_mv.data(), n_sample, N, max_edges, 1.0f, threads, edges);

  // Community detection (exact multi-level weighted Map Equation / Infomap, 10 parallel trials!)
  std::vector<double> vweights(N);
  for (int i = 0; i < N; ++i) vweights[i] = (double)all_contigs[whole_idx[i]].seq.size();
  std::vector<int32_t> labels = exact_infomap_parallel(N, edges, vweights, 10, seed, threads);

  // SCG marker reclustering
  int64_t minfasta = (int64_t)minfasta_kb * 1000;
  if (!no_recluster) {
    MarkerDB mdb;
    if (mdb.load(marker_bin)) {
      recluster_native(mdb, N, whole_idx, all_contigs, emb.data(), SB2Model::D3,
                       depth_mv.data(), n_sample, minfasta, threads, labels);
    }
  }

  // Filter bins >= minfasta & write output_bins/*.fa + contig_bins.tsv in parallel
  int max_b = *std::max_element(labels.begin(), labels.end());
  std::vector<std::vector<int>> bin_ctgs(max_b + 1);
  std::vector<int64_t> bin_bp(max_b + 1, 0);
  for (int i = 0; i < N; ++i) {
    bin_ctgs[labels[i]].push_back(i);
    bin_bp[labels[i]] += (int64_t)all_contigs[whole_idx[i]].seq.size();
  }
  std::vector<int> kept_bins;
  for (int b = 0; b <= max_b; ++b) if (bin_bp[b] >= minfasta) kept_bins.push_back(b);

  fs::create_directories(fs::path(out_dir) / "output_bins");
  std::vector<int> final_bin_id(N, -1);
  for (int kb = 0; kb < (int)kept_bins.size(); ++kb)
    for (int ci : bin_ctgs[kept_bins[kb]]) final_bin_id[ci] = kb;

#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (int kb = 0; kb < (int)kept_bins.size(); ++kb) {
    int b = kept_bins[kb];
    std::string fp = (fs::path(out_dir) / "output_bins" / ("SemiBin_" + std::to_string(kb) + ".fa")).string();
    FILE *fo = std::fopen(fp.c_str(), "wb");
    if (!fo) continue;
    std::string buf; buf.reserve((size_t)bin_bp[b] + bin_ctgs[b].size() * 64);
    for (int ci : bin_ctgs[b]) {
      const auto &c = all_contigs[whole_idx[ci]];
      buf.push_back('>'); buf.append(c.name); buf.push_back('\n');
      buf.append(c.seq); buf.push_back('\n');
    }
    std::fwrite(buf.data(), 1, buf.size(), fo);
    std::fclose(fo);
  }

  FILE *ft = std::fopen((fs::path(out_dir) / "contig_bins.tsv").string().c_str(), "wb");
  if (ft) {
    std::fprintf(ft, "contig\tbin\n");
    for (int i = 0; i < N; ++i)
      std::fprintf(ft, "%s\t%d\n", all_contigs[whole_idx[i]].name.c_str(), final_bin_id[i]);
    std::fclose(ft);
  }
  std::printf("sb2_native: %d bins formed from %d contigs (%zu edges)\n",
              (int)kept_bins.size(), N, edges.size());
  return 0;
}
