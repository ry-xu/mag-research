#ifndef METABAT_H_
#define METABAT_H_

#include <algorithm>
#include <cstdarg>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <sys/time.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <sys/sysinfo.h>
#endif
#include <zlib.h>

#include "OpenMP.h"
#include "ProgressTracker.h"
#include "kseq.h"
#include "version.h"
KSEQ_INIT(gzFile, gzread)

#include "cuckoohash_map.hh"
#include "ranker.h"
#include "tile.h"

// force BOOST ublas optimizations
#define BOOST_UBLAS_INLINE inline
#define BOOST_UBLAS_CHECK_ENABLE 0
#define BOOST_UBLAS_USE_FAST_SAME
#define BOOST_UBLAS_TYPE_CHECK 0

#include <boost/dynamic_bitset.hpp>
#include <boost/filesystem.hpp>
#include <boost/math/distributions.hpp>
#include <boost/program_options.hpp>
#include <boost/system/error_code.hpp>
#include <string>

#if (BOOST_VERSION / 100000 == 1) && (BOOST_VERSION / 100 % 1000 == 64)
#include <boost/serialization/array_wrapper.hpp>
#endif

#include <boost/numeric/ublas/matrix.hpp>
#include <boost/numeric/ublas/matrix_proxy.hpp>

using std::cerr;
using std::cout;
using std::endl;
namespace po = boost::program_options;

// always use double when summing many values together to avoid precision issues

// for TNF and ABD calcs use float to when SURPRISINGLY_NOT_FASTER is defined
//#define SURPRISINGLY_NOT_FASTER
#ifdef SURPRISINGLY_NOT_FASTER
typedef float CALC_TYPE;
#else
typedef double CALC_TYPE;
#endif

// use floats for most every value when NO_MEASUREABLE_DIFFERNCE_SMALLER_CALC is
// defined
//#define NO_MEASUREABLE_DIFFERNCE_SMALLER_CALC
#ifdef NO_MEASUREABLE_DIFFERNCE_SMALLER_CALC
typedef float Distance;
#else
typedef double Distance;
#endif

// use floats to store larger arrays and matrixes when SMALLER_STORED is defined
#define SMALLER_STORED
#ifdef SMALLER_STORED
typedef float StoredDistance;
#else
typedef double StoredDistance;
#endif

typedef Distance Similarity;
#define LOG log
#define LOG10 log10
#define SQRT sqrt
#define EXP exp
#define POW pow
#define FABS fabs

typedef std::pair<size_t, StoredDistance> Edge;

typedef boost::math::normal_distribution<StoredDistance> Normal;

static const std::string version = MetaBAT_VERSION;
static const std::string DATE = MetaBAT_BUILD_DATE;
static bool verbose = false;
static bool quiet = false;
static bool debug = false;
static bool noBinOut = false;
static bool noSampleDepths = false;
static Distance mergeSamplesCosign = 1.0;
static size_t minClsSize = 200000;
static size_t minContig = 2500; // minimum contig size for binning
static std::string inFile;
static std::string abdFile;
static bool cvExt;
static std::string outFile;
static bool onlyLabel = false;
static bool noAdd = false;
static size_t minSmallContig =
    1000;          // minimum contig size for small contig binning
size_t minCS = 10; // minimum cluster size for additional recruiting
static bool recruitToAbdCentroid = false;
static Distance recruitWithTNFMin = 0.0;
static size_t numThreads = 0;
static Similarity maxP = 95;
static Similarity minS = 60;
static Similarity pTNF = 0;
static Distance minCV = 1.0; /// TODO adjust to 0.1?
static Distance minCVSum = 1;
static bool saveCls = false;
static bool outUnbinned = false;
static size_t minSample = 3;
static unsigned long long totalSize = 0, totalSize1 = 0;

static size_t maxEdges = 200;
static const char line_delim = '\n';
static const char tab_delim = '\t';
static const char fasta_delim = '>';
static const std::size_t buf_size = 1024 * 1024;

static std::vector<std::string> contig_names;
static std::vector<std::string> small_contig_names;
static std::vector<std::string> seqs;
static std::vector<std::string> small_seqs;
static std::vector<StoredDistance> logSizes;

typedef std::vector<size_t> ContigVector;
typedef std::unordered_set<size_t> ContigSet;
typedef std::unordered_map<int, ContigVector> ClassMap;

static size_t nobs = 0;  //# of large
static size_t nobs1 = 0; //# of small

typedef boost::numeric::ublas::matrix<StoredDistance> Matrix;
typedef boost::numeric::ublas::matrix_row<Matrix> MatrixRowType;
typedef boost::numeric::ublas::matrix_column<Matrix> MatrixColumnType;

static Matrix ABD;
static Matrix ABD_VAR;
static Matrix ABD_centroids;
static Matrix small_ABD;

static Matrix TNF;
static Matrix TNF_centroids;

static size_t nABD = 0;
static const size_t nTNF = 136;
static unsigned long long seed = 0;

static size_t countLines(const char *f);
static size_t ncols(std::ifstream &is, int skip);
static size_t ncols(const char *f, int skip);

static double cal_abd_dist(size_t r1, size_t r2, size_t i, bool &nz);
void generateTNF(MatrixRowType, const string &);
void generateTNF(MatrixRowType, const std::vector<string> &);
static double cal_tnf_dist(size_t r1, size_t r2, const Matrix &TNF1 = TNF,
                           const Matrix &TNF2 = TNF);

static std::istream &safeGetline(std::istream &is, std::string &t);

// http://gbe.oxfordjournals.org/content/4/4/501.full
// 136 Tetranucleotides from TNFDistance = (4^4 - 16) / 2 + 16
static const std::string TN[] = {
    "GGTA", "AGCC", "AAAA", "ACAT", "AGTC", "ACGA", "CATA", "CGAA", "AAGT",
    "CAAA", "CCAG", "GGAC", "ATTA", "GATC", "CCTC", "CTAA", "ACTA", "AGGC",
    "GCAA", "CCGC", "CGCC", "AAAC", "ACTC", "ATCC", "GACC", "GAGA", "ATAG",
    "ATCA", "CAGA", "AGTA", "ATGA", "AAAT", "TTAA", "TATA", "AGTG", "AGCT",
    "CCAC", "GGCC", "ACCC", "GGGA", "GCGC", "ATAC", "CTGA", "TAGA", "ATAT",
    "GTCA", "CTCC", "ACAA", "ACCT", "TAAA", "AACG", "CGAG", "AGGG", "ATCG",
    "ACGC", "TCAA", "CTAC", "CTCA", "GACA", "GGAA", "CTTC", "GCCC", "CTGC",
    "TGCA", "GGCA", "CACG", "GAGC", "AACT", "CATG", "AATT", "ACAG", "AGAT",
    "ATAA", "CATC", "GCCA", "TCGA", "CACA", "CAAC", "AAGG", "AGCA", "ATGG",
    "ATTC", "GTGA", "ACCG", "GATA", "GCTA", "CGTC", "CCCG", "AAGC", "CGTA",
    "GTAC", "AGGA", "AATG", "CACC", "CAGC", "CGGC", "ACAC", "CCGG", "CCGA",
    "CCCC", "TGAA", "AACA", "AGAG", "CCCA", "CGGA", "TACA", "ACCA", "ACGT",
    "GAAC", "GTAA", "ATGC", "GTTA", "TCCA", "CAGG", "ACTG", "AAAG", "AAGA",
    "CAAG", "GCGA", "AACC", "ACGG", "CCAA", "CTTA", "AGAC", "AGCG", "GAAA",
    "AATC", "ATTG", "GCAC", "CCTA", "CGAC", "CTAG", "AGAA", "CGCA", "CGCG",
    "AATA"};

// Palindromic sequences
static const std::string TNP[] = {
    "ACGT", "AGCT", "TCGA", "TGCA", "CATG", "CTAG", "GATC", "GTAC",
    "ATAT", "TATA", "CGCG", "GCGC", "AATT", "TTAA", "CCGG", "GGCC"};

static const char bases[]{'A', 'C', 'G', 'T'};

// return A C G T (0-3) or 4 if not a base
static int baseToNumber(const char base) {
  int num = 0;
  switch (base) {
  case ('A'):
  case ('a'):
    num = 0;
    break;
  case ('C'):
  case ('c'):
    num = 1;
    break;
  case ('G'):
  case ('g'):
    num = 2;
    break;
  case ('T'):
  case ('t'):
    num = 3;
    break;
  default:
    num = 4;
  }
  return num;
}

// returns 0-255 for any valid tetamer with A C G or T and 256 for an invalid
// one
static int tnToNumber(const char *seq) {
  int num0 = baseToNumber(seq[0]);
  int num1 = baseToNumber(seq[1]);
  int num2 = baseToNumber(seq[2]);
  int num3 = baseToNumber(seq[3]);
  if (num0 == 4 || num1 == 4 || num2 == 4 || num3 == 4) {
    return 256;
  } else {
    return num0 + 4 * num1 + 16 * num2 + 64 * num3;
  }
}

static std::unordered_map<std::string, int> TNmap;
static std::unordered_set<std::string> TNPmap;
static std::vector<int>
    TNLookup; // lookup table 0 - 255 of raw 4-mer to tetramer index in TNF

static bool revComp(char *s, int size) {
  for (int i = 0; i < size; ++i) {
    if (s[i] == 'A')
      s[i] = 'T';
    else if (s[i] == 'T')
      s[i] = 'A';
    else if (s[i] == 'C')
      s[i] = 'G';
    else if (s[i] == 'G')
      s[i] = 'C';
    else
      return false;
  }
  return true;
}

static timeval t1, t2;

static void print_message(const char *format, ...) {
  va_list argptr;
  va_start(argptr, format);
  vfprintf(stdout, format, argptr);
  cout.flush();
  va_end(argptr);
}

static void verbose_message(const char *format, ...) {
  if (verbose) {
    gettimeofday(&t2, NULL);
    int elapsed = (int)(((t2.tv_sec - t1.tv_sec) * 1000.0 +
                         (t2.tv_usec - t1.tv_usec) / 1000.0) /
                        1000.0); // seconds
    printf("[%02d:%02d:%02d] ", elapsed / 3600, (elapsed % 3600) / 60,
           elapsed % 60);
    va_list argptr;
    va_start(argptr, format);
    vfprintf(stdout, format, argptr);
    cout.flush();
    va_end(argptr);
  }
}

class Graph {
public:
  size_t n;
  std::vector<size_t> from;
  std::vector<size_t> to;
  std::vector<std::vector<size_t>>
      incs; // incidence list which has edge id instead of node id (compared to
            // adjacent list)
  std::vector<StoredDistance> sTNF;
  std::vector<StoredDistance> sSCR; // composite score (weight) of sTNF and sABD
  std::vector<double> log1m_sSCR;
  std::vector<uint8_t> connected_bitmap;
  size_t connected_count = 0;
  ContigSet connected_nodes;
  bool hasEdges;

  Graph(size_t num_nodes, bool hasEdges = false)
      : n(num_nodes), hasEdges(hasEdges) {
    if (hasEdges) {
      incs.resize(num_nodes);
      connected_bitmap.assign(num_nodes, 0);
    }
  }

  ~Graph() {}

  size_t getNodeCount() { return n; }

  size_t getEdgeCount() { return from.size(); }

  size_t getOtherNode(size_t e, size_t v) {
    assert(e < from.size() && e < to.size());
    return from[e] == v ? to[e] : from[e];
  }
};

void gen_tnf_graph(Graph &g, Similarity cutoff);

static void trim_fasta_label(std::string &label) {
  size_t pos = label.find_first_of(" \t");
  if (pos != std::string::npos)
    label = label.substr(0, pos);
}

std::ostream &printFasta(std::ostream &os, string label, string seq) {
  int64_t len = seq.size();
  if (len == 0) {
    cerr << "Warning attempt to print an empty fasta!" << endl;
    return os;
  }
  os << fasta_delim << label << line_delim;
  const char *_seq = seq.c_str();
  const int maxWidth = 60;
  for (size_t s = 0; s < len; s += maxWidth) {
    int bytes = s + maxWidth < len ? maxWidth : len - s;
    os.write(_seq + s, bytes);
    os << line_delim;
  }
  return os;
}

// Fisher-Yates shuffle
// http://stackoverflow.com/questions/9345087/choose-m-elements-randomly-from-a-vector-containing-n-elements
template <class bidiiter>
bidiiter random_unique(bidiiter begin, bidiiter end, size_t num_random) {
  size_t left = std::distance(begin, end);
  while (num_random--) {
    bidiiter r = begin;
    std::advance(r, rand() % left);
    std::swap(*begin, *r);
    ++begin;
    --left;
  }
  return begin;
}

#ifdef __APPLE__
vm_statistics_data_t vmStats;
mach_msg_type_number_t infoCount = HOST_VM_INFO_COUNT;
#else
struct sysinfo memInfo;
#endif
double totalPhysMem = 0.;

int parseLine(char *line) {
  int i = strlen(line);
  while (*line < '0' || *line > '9')
    line++;
  line[i - 3] = '\0';
  i = atoi(line);
  return i;
}

double getTotalPhysMem() {
  if (totalPhysMem < 1) {
#ifdef __APPLE__
    kern_return_t kernReturn = host_statistics(
        mach_host_self(), HOST_VM_INFO, (host_info_t)&vmStats, &infoCount);
    if (kernReturn != KERN_SUCCESS)
      return 0;
    return (vm_page_size * (vmStats.wire_count + vmStats.active_count +
                            vmStats.inactive_count + vmStats.free_count)) /
           1024;
#else
    sysinfo(&memInfo);
    long long _totalPhysMem = memInfo.totalram;
    _totalPhysMem *= memInfo.mem_unit;
    totalPhysMem = (double)_totalPhysMem / 1024; // kb
#endif
  }
  return totalPhysMem;
}

// http://blog.csdn.net/hengshan/article/details/9201929
int getFreeMem() {
#ifdef __APPLE__
  kern_return_t kernReturn = host_statistics(mach_host_self(), HOST_VM_INFO,
                                             (host_info_t)&vmStats, &infoCount);
  if (kernReturn != KERN_SUCCESS)
    return 0;
  return (vm_page_size * vmStats.free_count) / 1024;
#else
  FILE *file = fopen("/proc/meminfo", "r");
  size_t result = 0;
  char line[128];

  while (fgets(line, 128, file) != NULL) {
    if (strncmp(line, "MemFree:", 6) == 0 ||
        strncmp(line, "Buffers:", 6) == 0 || strncmp(line, "Cached:", 6) == 0 ||
        strncmp(line, "SwapFree:", 6) == 0) {
      result += parseLine(line);
    }
  }
  fclose(file);
  return result; // Kb
#endif
}

double getUsedPhysMem() {
  return (getTotalPhysMem() - getFreeMem()) / 1024. / 1024.;
}

static inline double fast_chi2_cdf_even(size_t k, double t) {
  if (t <= 0.0) return 0.0;
  if (k == 1) return -std::expm1(-t);
  if (k <= 48 && t < 500.0) {
    double term = 1.0, sum = 1.0;
    for (size_t m = 1; m < k; ++m) {
      term *= t / (double)m;
      sum += term;
    }
    double q = std::exp(-t) * sum;
    return q >= 1.0 ? 0.0 : (q <= 0.0 ? 1.0 : 1.0 - q);
  }
  boost::math::chi_squared chi_sqr_dist((double)(2 * k));
  return boost::math::cdf(chi_sqr_dist, 2.0 * t);
}

int label_propagation(Graph &g, std::vector<size_t> &membership,
                      std::vector<size_t> &node_order) {
  size_t no_of_nodes = g.getNodeCount();
  size_t no_of_edges = g.getEdgeCount();
  if (no_of_nodes == 0 || no_of_edges == 0) return 0;
  if (membership.size() != no_of_nodes) {
    membership.resize(no_of_nodes);
    std::iota(membership.begin(), membership.end(), 0);
  }

  std::vector<std::vector<size_t>> visited(no_of_nodes);
  std::vector<uint8_t> blacklist(no_of_nodes, 0);
  const size_t *from_ptr = g.from.data();
  const size_t *to_ptr = g.to.data();
  const double *log1m_ptr = g.log1m_sSCR.data();
  size_t *mem_ptr = membership.data();

  // Reusable unordered_map (only used when a node has >=2 distinct neighbor clusters!)
  typedef std::pair<StoredDistance, size_t> ScoreCount;
  typedef std::unordered_map<size_t, ScoreCount> NeighborScoreMap;
  NeighborScoreMap neighbor_scores;
  neighbor_scores.reserve(32);

  size_t nLeftMin = INT_MAX;
  size_t attempt = 0;
  bool running = true;
  while (running) {
    running = false;
    size_t nLeft = 0;

    for (size_t i = 0; i < node_order.size(); ++i) {
      size_t v1 = node_order[i];
      const auto &ineis = g.incs[v1];
      const size_t deg = ineis.size();
      if (deg == 0) continue;

      const size_t *e_ptr = ineis.data();
      // Fast check: do all neighbors share the exact same cluster? (Very common!)
      size_t first_e = e_ptr[0];
      size_t first_k = mem_ptr[(from_ptr[first_e] == v1) ? to_ptr[first_e] : from_ptr[first_e]];
      bool all_same = true;
      for (size_t j = 1; j < deg; ++j) {
        size_t e = e_ptr[j];
        size_t k = mem_ptr[(from_ptr[e] == v1) ? to_ptr[e] : from_ptr[e]];
        if (k != first_k) { all_same = false; break; }
      }

      size_t best_k;
      if (all_same) {
        best_k = first_k;
      } else {
        neighbor_scores.clear();
        for (size_t j = 0; j < deg; ++j) {
          size_t e = e_ptr[j];
          size_t k = mem_ptr[(from_ptr[e] == v1) ? to_ptr[e] : from_ptr[e]];
          auto &sc = neighbor_scores[k];
          sc.first += (StoredDistance)log1m_ptr[e];
          sc.second++;
        }
        auto best_it = neighbor_scores.begin();
        for (auto it = neighbor_scores.begin(); it != neighbor_scores.end(); ++it) {
          it->second.first = (StoredDistance)fast_chi2_cdf_even(it->second.second, -(double)it->second.first);
          if (it != neighbor_scores.begin() && best_it->second.first < it->second.first) {
            best_it = it;
          }
        }
        best_k = best_it->first;
      }

      size_t kPrev = mem_ptr[v1];
      if (kPrev != best_k && !blacklist[v1]) {
        mem_ptr[v1] = best_k;
        auto &vis = visited[v1];
        bool seen = false;
        for (size_t vk : vis) { if (vk == best_k) { seen = true; break; } }
        if (!seen) {
          nLeft++;
          running = true;
          vis.push_back(best_k);
        } else {
          blacklist[v1] = 1;
        }
      }
    }

    if (nLeft < nLeftMin) { nLeftMin = nLeft; attempt = 0; }
    else { if (++attempt >= 10) break; }
  }
  return 0;
}

StoredDistance get_element(Matrix const &m, int i, int j) { return m(i, j); }

struct CompareEdge {
  constexpr bool operator()(Edge const &a, Edge const &b) const noexcept {
    return a.second > b.second;
  }
};

void rescue_singletons(ClassMap &cls);
void output_bins(ClassMap &cls);
size_t gen_tnf_graph_sample(Distance coverage = 1., bool full = false);
double cal_abd_corr(size_t r1, size_t r2, bool second_is_small = false,
                    bool first_is_centroid = false);
// bool is_small = false, bool is_centroid = false);

#endif
