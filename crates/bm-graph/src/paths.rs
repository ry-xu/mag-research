// Final stage: map reads onto graph nodes (per-sample read-touch profiles + read/pair links), then
// grow contigs from long seed nodes, choosing at each fork by (1) read/pair links from the recent path,
// (2) multi-sample depth-profile deviance against the path's own profile, (3) dropping tips.
use crate::graph::Graph;
use crate::peel::FastU64Map;
use crate::softflow::{emb_cos, soft_p_same, SoftFlowData};
use crate::io::{par_fold, FxHashMap, Reads};
use crate::kmer::{Kctx, Km, Okm};
use crate::table::{for_kmers, FTable};
use crate::unitig::{UGraph, UNSET};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

#[inline(always)]
pub fn exit_end(n: u32, rev: bool) -> u32 {
    2 * n + if rev { 0 } else { 1 }
}
#[inline(always)]
pub fn entry_end(n: u32, rev: bool) -> u32 {
    2 * n + if rev { 1 } else { 0 }
}
#[inline(always)]
pub fn lkey(a: u32, b: u32) -> u64 {
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    ((x as u64) << 32) | y as u64
}

/// overlap code for a scaffold gap: next node follows after 10 Ns
pub const GAP: u32 = u32::MAX;

pub struct Mapped {
    pub prof: Vec<Vec<f32>>,                  // node -> per-sample read touches
    pub links: HashMap<u64, u32>,             // pooled end-pair links
    pub sample_links: Vec<HashMap<u64, u32>>, // per-sample end-pair links (M0)
    pub bp_prof: Vec<Vec<f64>>,               // placeholder for M0 API compatibility
}

#[inline(always)]
fn lookup_node<const N: usize>(t: &FTable<N>, ug: &UGraph, g: &Graph, x: &crate::kmer::Okm<N>) -> Option<(u32, bool)> {
    let (key, o) = x.canon();
    let gid = t.lookup(&key)?;
    let inf = ug.info[gid].load(Relaxed);
    if inf == UNSET {
        return None;
    }
    let uid = (inf >> 1) as usize;
    let ou = (inf & 1) as u8;
    let (node, _off, flip) = g.uloc[uid];
    if node == u32::MAX {
        return None;
    }
    let same = (o == ou) ^ flip;
    Some((node, !same))
}

fn read_path<const N: usize>(t: &FTable<N>, ug: &UGraph, g: &Graph, c: &Kctx, s: &[u8], out: &mut Vec<(u32, bool)>) {
    out.clear();
    let k = c.k;
    if s.len() < k {
        return;
    }
    // Adaptive stride-16 probing: ~10x fewer random DRAM lookups!
    // Whenever consecutive probes hit the same (node, rev), skip intermediate bases;
    // whenever a probe misses or switches node, backfill the exact gap [prev_p+1 .. p] so zero short nodes are missed!
    const STRIDE: usize = 16;
    let mut last_p: usize = usize::MAX;
    let mut last_hit: Option<(u32, bool)> = None;
    let mut x = crate::kmer::Okm::<N>::new();
    let mut valid = 0usize;
    let n = s.len();
    for (i, &b) in s.iter().enumerate() {
        if b > 3 {
            valid = 0;
            last_p = usize::MAX;
            last_hit = None;
            continue;
        }
        x.push(b, c);
        valid += 1;
        if valid < k {
            continue;
        }
        let p = i + 1 - k;
        let is_probe = (p % STRIDE == 0) || (i + 1 == n) || (i + 1 < n && s[i + 1] > 3) || (valid == k);
        if !is_probe {
            continue;
        }
        let cur_hit = lookup_node(t, ug, g, &x);
        if last_p != usize::MAX && p > last_p + 1 && cur_hit != last_hit {
            // Backfill exact intermediate k-mers [last_p + 1 .. p)
            let mut bx = crate::kmer::Okm::<N>::new();
            let mut bv = 0usize;
            for q in (last_p + 1)..(p + k - 1) {
                let bb = s[q];
                if bb > 3 {
                    bv = 0;
                    continue;
                }
                bx.push(bb, c);
                bv += 1;
                if bv >= k {
                    if let Some(e) = lookup_node(t, ug, g, &bx) {
                        if out.last() != Some(&e) {
                            out.push(e);
                        }
                    }
                }
            }
        }
        if let Some(e) = cur_hit {
            if out.last() != Some(&e) {
                out.push(e);
            }
        }
        last_p = p;
        last_hit = cur_hit;
    }
}

const MULTI21: u64 = u64::MAX;
const IDX21_SHARDS: usize = 64;

struct ShardedIdx21 {
    shards: Vec<FastU64Map>,
}

impl ShardedIdx21 {
    #[inline(always)]
    fn get(&self, k: u64, h: u64) -> Option<u64> {
        let s = ((h >> 58) as usize) & (IDX21_SHARDS - 1);
        self.shards[s].get(k)
    }
}

/// Parallel sharded fractional-hash (1/8) 21-mer fallback index:
/// ~15x faster parallel build + 8x fewer random DRAM probes in fallback_map_read!
fn build_idx21(g: &Graph, threads: usize) -> ShardedIdx21 {
    let c21 = Kctx::new(21);
    let nn = g.nodes.len();
    let parts: Vec<Vec<Vec<(u64, u64)>>> = par_fold(
        nn,
        2048,
        threads,
        || (0..IDX21_SHARDS).map(|_| Vec::new()).collect::<Vec<Vec<(u64, u64)>>>(),
        |bucks, a, b| {
            for nid in a..b {
                let nd = &g.nodes[nid];
                if !nd.alive || nd.seq.len() < 100 {
                    continue;
                }
                for_kmers::<1, _>(&nd.seq, &c21, |p, x| {
                    let (key, o) = x.canon();
                    let h = key.hash();
                    if (h & 7) != 0 {
                        return;
                    }
                    let s = ((h >> 58) as usize) & (IDX21_SHARDS - 1);
                    let v = ((nid as u64) << 32) | ((p as u64) << 1) | (o as u64);
                    bucks[s].push((key.0[0], v));
                });
            }
        },
    );
    let mut by_s: Vec<Vec<Vec<(u64, u64)>>> = (0..IDX21_SHARDS).map(|_| Vec::with_capacity(parts.len())).collect();
    for tb in parts {
        for (si, v) in tb.into_iter().enumerate() {
            if !v.is_empty() {
                by_s[si].push(v);
            }
        }
    }
    let by_s_m: Vec<std::sync::Mutex<Vec<Vec<(u64, u64)>>>> = by_s.into_iter().map(std::sync::Mutex::new).collect();
    let built: Vec<Vec<(usize, FastU64Map)>> = par_fold(IDX21_SHARDS, 1, threads, Vec::new, |out, a, b| {
        for si in a..b {
            let chunks = std::mem::take(&mut *by_s_m[si].lock().unwrap());
            let est: usize = chunks.iter().map(|c| c.len()).sum();
            let mut m = FastU64Map::with_capacity(est);
            for ch in chunks {
                for (k, v) in ch {
                    m.insert_unique(k, v);
                }
            }
            out.push((si, m));
        }
    });
    let mut slots: Vec<Option<FastU64Map>> = (0..IDX21_SHARDS).map(|_| None).collect();
    for part in built {
        for (si, m) in part {
            slots[si] = Some(m);
        }
    }
    ShardedIdx21 { shards: slots.into_iter().map(|x| x.unwrap()).collect() }
}

fn fallback_map_read(idx21: &ShardedIdx21, g: &Graph, c21: &Kctx, s: &[u8], out: &mut Vec<(u32, bool)>) -> bool {
    let rl = s.len();
    if rl < 75 {
        return false;
    }
    let mut hits: Vec<(u32, i32, bool)> = Vec::new();
    for_kmers::<1, _>(s, c21, |p, x| {
        let (key, ro) = x.canon();
        let h = key.hash();
        if (h & 7) != 0 {
            return;
        }
        if let Some(v) = idx21.get(key.0[0], h) {
            if v == MULTI21 {
                return;
            }
            let nid = (v >> 32) as u32;
            let npos = ((v >> 1) & 0x7FFF_FFFF) as i32;
            let no = (v & 1) as u8;
            let read_rc = ro != no;
            let est_start = if !read_rc {
                npos - (p as i32)
            } else {
                npos - ((rl - p - 21) as i32)
            };
            hits.push((nid, est_start, read_rc));
        }
    });
    if hits.is_empty() {
        return false;
    }
    // Cluster hits by (nid, read_rc, est_start within +-3) deterministically
    hits.sort_unstable();
    let mut best_cand = (0u32, 0i32, false);
    let mut best_cnt = 0usize;
    let mut i = 0usize;
    while i < hits.len() {
        let (nid, st0, rc) = hits[i];
        let mut j = i + 1;
        while j < hits.len() && hits[j].0 == nid && hits[j].2 == rc && (hits[j].1 - st0).abs() <= 3 {
            j += 1;
        }
        let cnt = j - i;
        if cnt > best_cnt {
            best_cnt = cnt;
            best_cand = (nid, hits[i + cnt / 2].1, rc);
        }
        i = j;
    }
    if best_cnt == 0 {
        return false;
    }
    let (nid, st, rc) = best_cand;
    let nseq = &g.nodes[nid as usize].seq;
    let nlen = nseq.len() as i32;
    let r_lo = (-st).max(0) as usize;
    let r_hi = ((nlen - st).min(rl as i32)).max(0) as usize;
    if r_hi <= r_lo || (r_hi - r_lo) < 75usize.min(rl) {
        return false;
    }
    let ovl = r_hi - r_lo;
    let max_mm = (ovl / 20).max(4);
    let mut mm = 0usize;
    for rpos in r_lo..r_hi {
        let rb = if !rc { s[rpos] } else { let b = s[rl - 1 - rpos]; if b < 4 { 3 - b } else { 4 } };
        let nb = nseq[(st + rpos as i32) as usize];
        if rb != nb {
            mm += 1;
            if mm > max_mm {
                return false;
            }
        }
    }
    out.push((nid, rc));
    true
}


const GKI_SHARDS: usize = 256;
const GKI_POS_MASK: u64 = (1u64 << 34) - 1;
const GKI_TAG_MASK: u64 = (1u64 << 29) - 1;

#[inline(always)]
fn eq_kmer_seq<const N: usize>(seq: &[u8], km: &Km<N>, k: usize) -> bool {
    let mut rem = k;
    let mut pos = 0usize;
    let mut w_idx = (2 * (k - 1)) / 64;
    let mut w = km.0[w_idx];
    let mut bit = (2 * (k - 1)) % 64;
    while rem > 0 {
        let expected = ((w >> bit) & 3) as u8;
        if unsafe { *seq.get_unchecked(pos) } != expected {
            return false;
        }
        pos += 1;
        rem -= 1;
        if bit == 0 {
            if rem > 0 {
                w_idx -= 1;
                w = km.0[w_idx];
                bit = 62;
            }
        } else {
            bit -= 2;
        }
    }
    true
}

/// Compact 8 B/slot k-mer index over ONLY surviving cleaned Graph nodes (drops 15+ GB FTable<4> + 1.9 GB UGraph.info!).
/// Slot layout (u64): [tag29 (35..64, non-zero) | orient:1 (34) | global_pos:34 (0..34)].
/// Verified 100% exact against `g.nodes[nid].seq[local_pos..local_pos+k]` on every tag match.
struct GraphKmerIndex {
    shards: Vec<Vec<u64>>,
    node_off: Vec<u64>,
    blk_nid: Vec<u32>,
    k: usize,
}

impl GraphKmerIndex {
    fn build<const N: usize>(g: &Graph, stitched_spans: &FxHashMap<u32, Vec<(u32, u32)>>, threads: usize) -> Self {
        let k = g.k;
        let c = Kctx::new(k);
        let nn = g.nodes.len();
        let mut node_off = Vec::with_capacity(nn + 1);
        let mut tot: u64 = 0;
        for nd in &g.nodes {
            node_off.push(tot);
            if nd.alive {
                tot += nd.seq.len() as u64;
            }
        }
        node_off.push(tot);
        assert!(tot < (1u64 << 34), "GraphKmerIndex total_bp {} exceeds 16 Gbp limit", tot);

        let nblk = ((tot >> 10) as usize) + 1;
        let mut blk_nid = vec![0u32; nblk];
        let mut cur_n = 0usize;
        for b in 0..nblk {
            let bp = (b as u64) << 10;
            while cur_n + 1 < nn && node_off[cur_n + 1] <= bp {
                cur_n += 1;
            }
            blk_nid[b] = cur_n as u32;
        }

        // Pass 1: exact per-shard k-mer counts (zero extra RAM!)
        let cnt_parts: Vec<[usize; GKI_SHARDS]> = par_fold(
            nn,
            512,
            threads,
            || [0usize; GKI_SHARDS],
            |cnts, a, b| {
                for nid in a..b {
                    let nd = &g.nodes[nid];
                    if !nd.alive || nd.seq.len() < k {
                        continue;
                    }
                    if let Some(spans) = stitched_spans.get(&(nid as u32)) {
                        for &(s0, s1) in spans {
                            let s0 = s0 as usize;
                            let s1 = (s1 as usize).min(nd.seq.len());
                            if s1 >= s0 + k {
                                for_kmers::<N, _>(&nd.seq[s0..s1], &c, |_, x| {
                                    let (key, _) = x.canon();
                                    let h = key.hash();
                                    cnts[(h as usize) & (GKI_SHARDS - 1)] += 1;
                                });
                            }
                        }
                    } else {
                        for_kmers::<N, _>(&nd.seq, &c, |_, x| {
                            let (key, _) = x.canon();
                            let h = key.hash();
                            cnts[(h as usize) & (GKI_SHARDS - 1)] += 1;
                        });
                    }
                }
            },
        );
        let mut shard_cnt = [0usize; GKI_SHARDS];
        for p in cnt_parts {
            for s in 0..GKI_SHARDS {
                shard_cnt[s] += p[s];
            }
        }
        let shards_m: Vec<std::sync::Mutex<Vec<u64>>> = (0..GKI_SHARDS)
            .map(|s| {
                let cap = ((shard_cnt[s] * 118 / 100) + 16).max(16);
                std::sync::Mutex::new(vec![0u64; cap])
            })
            .collect();

        // Pass 2: parallel buffered insertion into pre-sized 256 shards (< 1 MB buffer/thread)
        let node_off_ref = &node_off;
        par_fold(
            nn,
            512,
            threads,
            || (0..GKI_SHARDS).map(|_| Vec::<(u64, u64)>::with_capacity(64)).collect::<Vec<_>>(),
            |bufs, a, b| {
                let flush_one = |s: usize, buf: &mut Vec<(u64, u64)>| {
                    if buf.is_empty() {
                        return;
                    }
                    let mut sh = shards_m[s].lock().unwrap();
                    let cap = sh.len();
                    for &(h_slot, entry) in buf.iter() {
                        let mut i = ((h_slot as u128 * cap as u128) >> 64) as usize;
                        while unsafe { *sh.get_unchecked(i) } != 0 {
                            i += 1;
                            if i == cap {
                                i = 0;
                            }
                        }
                        unsafe { *sh.get_unchecked_mut(i) = entry };
                    }
                    buf.clear();
                };
                for nid in a..b {
                    let nd = &g.nodes[nid];
                    if !nd.alive || nd.seq.len() < k {
                        continue;
                    }
                    let base_off = node_off_ref[nid];
                    let mut push_kmer = |local_p: usize, x: &Okm<N>| {
                        let (key, ou) = x.canon();
                        let h = key.hash();
                        let s = (h as usize) & (GKI_SHARDS - 1);
                        let mut tag29 = (h >> 35) & GKI_TAG_MASK;
                        if tag29 == 0 {
                            tag29 = 1;
                        }
                        let h_slot = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let gpos = base_off + local_p as u64;
                        let entry = (tag29 << 35) | ((ou as u64) << 34) | gpos;
                        bufs[s].push((h_slot, entry));
                        if bufs[s].len() >= 256 {
                            flush_one(s, &mut bufs[s]);
                        }
                    };
                    if let Some(spans) = stitched_spans.get(&(nid as u32)) {
                        for &(s0, s1) in spans {
                            let s0 = s0 as usize;
                            let s1 = (s1 as usize).min(nd.seq.len());
                            if s1 >= s0 + k {
                                for_kmers::<N, _>(&nd.seq[s0..s1], &c, |p, x| {
                                    push_kmer(s0 + p, x);
                                });
                            }
                        }
                    } else {
                        for_kmers::<N, _>(&nd.seq, &c, |p, x| {
                            push_kmer(p, x);
                        });
                    }
                }
                for s in 0..GKI_SHARDS {
                    flush_one(s, &mut bufs[s]);
                }
            },
        );
        let shards: Vec<Vec<u64>> = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
        GraphKmerIndex { shards, node_off, blk_nid, k }
    }

    #[inline(always)]
    fn lookup_node<const N: usize>(&self, g: &Graph, x: &Okm<N>) -> Option<(u32, bool)> {
        let (key, ox) = x.canon();
        let h = key.hash();
        let s = (h as usize) & (GKI_SHARDS - 1);
        let mut tag29 = (h >> 35) & GKI_TAG_MASK;
        if tag29 == 0 {
            tag29 = 1;
        }
        let h_slot = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let sh = unsafe { self.shards.get_unchecked(s) };
        let cap = sh.len();
        let mut i = ((h_slot as u128 * cap as u128) >> 64) as usize;
        loop {
            let v = unsafe { *sh.get_unchecked(i) };
            if v == 0 {
                return None;
            }
            if (v >> 35) == tag29 {
                let gpos = v & GKI_POS_MASK;
                let ou = ((v >> 34) & 1) as u8;
                let mut nid = unsafe { *self.blk_nid.get_unchecked((gpos >> 10) as usize) } as usize;
                while nid + 1 < self.node_off.len() && unsafe { *self.node_off.get_unchecked(nid + 1) } <= gpos {
                    nid += 1;
                }
                let local_pos = (gpos - unsafe { *self.node_off.get_unchecked(nid) }) as usize;
                let seq = &unsafe { g.nodes.get_unchecked(nid) }.seq;
                let target = if ox == ou { &x.f } else { &x.r };
                if eq_kmer_seq(&seq[local_pos..local_pos + self.k], target, self.k) {
                    return Some((nid as u32, ox != ou));
                }
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
    }
}

fn read_path_gki<const N: usize>(idx: &GraphKmerIndex, g: &Graph, c: &Kctx, s: &[u8], out: &mut Vec<(u32, bool)>) {
    out.clear();
    let k = c.k;
    if s.len() < k {
        return;
    }
    const STRIDE: usize = 16;
    let mut last_p: usize = usize::MAX;
    let mut last_hit: Option<(u32, bool)> = None;
    let mut x = Okm::<N>::new();
    let mut valid = 0usize;
    let n = s.len();
    for (i, &b) in s.iter().enumerate() {
        if b > 3 {
            valid = 0;
            last_p = usize::MAX;
            last_hit = None;
            continue;
        }
        x.push(b, c);
        valid += 1;
        if valid < k {
            continue;
        }
        let p = i + 1 - k;
        let is_probe = (p % STRIDE == 0) || (i + 1 == n) || (i + 1 < n && s[i + 1] > 3) || (valid == k);
        if !is_probe {
            continue;
        }
        let cur_hit = idx.lookup_node(g, &x);
        if last_p != usize::MAX && p > last_p + 1 && cur_hit != last_hit {
            let mut bx = Okm::<N>::new();
            let mut bv = 0usize;
            for q in (last_p + 1)..(p + k - 1) {
                let bb = s[q];
                if bb > 3 {
                    bv = 0;
                    continue;
                }
                bx.push(bb, c);
                bv += 1;
                if bv >= k {
                    if let Some(e) = idx.lookup_node(g, &bx) {
                        if out.last() != Some(&e) {
                            out.push(e);
                        }
                    }
                }
            }
        }
        if let Some(e) = cur_hit {
            if out.last() != Some(&e) {
                out.push(e);
            }
        }
        last_p = p;
        last_hit = cur_hit;
    }
}

pub fn map_reads_graph<const N: usize>(
    g: &Graph,
    stitched_spans: &FxHashMap<u32, Vec<(u32, u32)>>,
    reads: &Reads,
    threads: usize,
    map_fallback: bool,
) -> Mapped {
    let gki = GraphKmerIndex::build::<N>(g, stitched_spans, threads);
    let idx21 = if map_fallback && g.k > 21 { Some(build_idx21(g, threads)) } else { None };
    let c21 = Kctx::new(21);
    let c = Kctx::new(g.k);
    let ns = reads.nsamples;
    let nn = g.nodes.len();
    let use_tl_prof = nn.saturating_mul(ns) <= 4_000_000;
    let prof_at: Vec<AtomicU32> = if !use_tl_prof {
        (0..nn * ns).map(|_| AtomicU32::new(0)).collect()
    } else {
        Vec::new()
    };
    let npairs = reads.n() / 2;
    let parts: Vec<(FxHashMap<u64, u32>, Vec<FxHashMap<u64, u32>>, Vec<u32>)> = par_fold(
        npairs,
        2048,
        threads,
        || (
            FxHashMap::default(),
            if ns > 1 { (0..ns).map(|_| FxHashMap::default()).collect::<Vec<_>>() } else { Vec::new() },
            if use_tl_prof { vec![0u32; nn * ns] } else { Vec::new() },
        ),
        |(lk, slk, tl_prof), a, b| {
            let mut p1 = Vec::new();
            let mut p2 = Vec::new();
            let mut rb1 = Vec::new();
            let mut rb2 = Vec::new();
            let mut fr: Vec<(u32, bool)> = Vec::new();
            for p in a..b {
                let s = reads.pair_sample[p] as usize;
                reads.get_into(2 * p, &mut rb1);
                reads.get_into(2 * p + 1, &mut rb2);
                read_path_gki::<N>(&gki, g, &c, &rb1, &mut p1);
                read_path_gki::<N>(&gki, g, &c, &rb2, &mut p2);
                if let Some(ref i21) = idx21 {
                    if p1.is_empty() {
                        fallback_map_read(i21, g, &c21, &rb1, &mut p1);
                    }
                    if p2.is_empty() {
                        fallback_map_read(i21, g, &c21, &rb2, &mut p2);
                    }
                }
                for path in [&p1, &p2] {
                    for (i, &(n, _)) in path.iter().enumerate() {
                        if path[..i].iter().all(|x| x.0 != n) {
                            let slot = n as usize * ns + s;
                            if use_tl_prof {
                                unsafe { *tl_prof.get_unchecked_mut(slot) += 1; }
                            } else {
                                prof_at[slot].fetch_add(1, Relaxed);
                            }
                        }
                    }
                }
                fr.clear();
                fr.extend_from_slice(&p1);
                for &(n, r) in p2.iter().rev() {
                    let e = (n, !r);
                    if fr.last() != Some(&e) {
                        fr.push(e);
                    }
                }
                let m = fr.len().min(16);
                for i in 0..m {
                    for j in i + 1..m {
                        if fr[i].0 == fr[j].0 {
                            continue;
                        }
                        let key = lkey(exit_end(fr[i].0, fr[i].1), entry_end(fr[j].0, fr[j].1));
                        *lk.entry(key).or_insert(0) += 1;
                        if ns > 1 {
                            *slk[s].entry(key).or_insert(0) += 1;
                        }
                    }
                }
            }
        },
    );
    drop(gki);
    drop(idx21);
    let mut links_fx: FxHashMap<u64, u32> = FxHashMap::default();
    let mut sample_links_fx: Vec<FxHashMap<u64, u32>> = if ns > 1 {
        (0..ns).map(|_| FxHashMap::default()).collect()
    } else {
        Vec::new()
    };
    let mut prof_tot: Vec<u32> = if use_tl_prof { vec![0u32; nn * ns] } else { Vec::new() };
    for (p, sparts, tlp) in parts {
        if use_tl_prof {
            for (dst, &src) in prof_tot.iter_mut().zip(tlp.iter()) {
                *dst += src;
            }
        }
        if links_fx.is_empty() {
            links_fx = p;
        } else {
            for (k, v) in p {
                *links_fx.entry(k).or_insert(0) += v;
            }
        }
        if ns > 1 {
            for (s, sm) in sparts.into_iter().enumerate() {
                if sample_links_fx[s].is_empty() {
                    sample_links_fx[s] = sm;
                } else {
                    for (k, v) in sm {
                        *sample_links_fx[s].entry(k).or_insert(0) += v;
                    }
                }
            }
        }
    }
    let mut prof = vec![vec![0.0f32; ns]; nn];
    for n in 0..nn {
        for s in 0..ns {
            prof[n][s] = if use_tl_prof {
                prof_tot[n * ns + s] as f32
            } else {
                prof_at[n * ns + s].load(Relaxed) as f32
            };
        }
    }
    let mut links: HashMap<u64, u32> = HashMap::with_capacity(links_fx.len());
    links.extend(links_fx);
    let sample_links: Vec<HashMap<u64, u32>> = if ns > 1 {
        sample_links_fx.into_iter().map(|m| { let mut hm = HashMap::with_capacity(m.len()); hm.extend(m); hm }).collect()
    } else {
        vec![links.clone()]
    };
    eprintln!("[map] {} link keys", links.len());
    Mapped { prof, links, sample_links, bp_prof: Vec::new() }
}

#[allow(dead_code)]
pub fn map_reads<const N: usize>(t: &FTable<N>, ug: &UGraph, g: &Graph, reads: &Reads, threads: usize, map_fallback: bool) -> Mapped {
    let idx21 = if map_fallback && t.k > 21 { Some(build_idx21(g, threads)) } else { None };
    let c21 = Kctx::new(21);
    let c = Kctx::new(t.k);
    let ns = reads.nsamples;
    let nn = g.nodes.len();
    let use_tl_prof = nn.saturating_mul(ns) <= 4_000_000;
    let prof_at: Vec<AtomicU32> = if !use_tl_prof {
        (0..nn * ns).map(|_| AtomicU32::new(0)).collect()
    } else {
        Vec::new()
    };
    let npairs = reads.n() / 2;
    let parts: Vec<(FxHashMap<u64, u32>, Vec<FxHashMap<u64, u32>>, Vec<u32>)> = par_fold(
        npairs,
        2048,
        threads,
        || (
            FxHashMap::default(),
            if ns > 1 { (0..ns).map(|_| FxHashMap::default()).collect::<Vec<_>>() } else { Vec::new() },
            if use_tl_prof { vec![0u32; nn * ns] } else { Vec::new() },
        ),
        |(lk, slk, tl_prof), a, b| {
        let mut p1 = Vec::new();
        let mut p2 = Vec::new();
        let mut rb1 = Vec::new();
        let mut rb2 = Vec::new();
        let mut fr: Vec<(u32, bool)> = Vec::new();
        for p in a..b {
            let s = reads.pair_sample[p] as usize;
            reads.get_into(2 * p, &mut rb1);
            reads.get_into(2 * p + 1, &mut rb2);
            read_path(t, ug, g, &c, &rb1, &mut p1);
            read_path(t, ug, g, &c, &rb2, &mut p2);
            if let Some(ref i21) = idx21 {
                if p1.is_empty() {
                    fallback_map_read(i21, g, &c21, &rb1, &mut p1);
                }
                if p2.is_empty() {
                    fallback_map_read(i21, g, &c21, &rb2, &mut p2);
                }
            }
            for path in [&p1, &p2] {
                for (i, &(n, _)) in path.iter().enumerate() {
                    if path[..i].iter().all(|x| x.0 != n) {
                        let slot = n as usize * ns + s;
                        if use_tl_prof {
                            unsafe { *tl_prof.get_unchecked_mut(slot) += 1; }
                        } else {
                            prof_at[slot].fetch_add(1, Relaxed);
                        }
                    }
                }
            }
            fr.clear();
            fr.extend_from_slice(&p1);
            for &(n, r) in p2.iter().rev() {
                let e = (n, !r);
                if fr.last() != Some(&e) {
                    fr.push(e);
                }
            }
            let m = fr.len().min(16);
            for i in 0..m {
                for j in i + 1..m {
                    if fr[i].0 == fr[j].0 {
                        continue;
                    }
                    let key = lkey(exit_end(fr[i].0, fr[i].1), entry_end(fr[j].0, fr[j].1));
                    *lk.entry(key).or_insert(0) += 1;
                    if ns > 1 {
                        *slk[s].entry(key).or_insert(0) += 1;
                    }
                }
            }
        }
    });
    let mut links_fx: FxHashMap<u64, u32> = FxHashMap::default();
    let mut sample_links_fx: Vec<FxHashMap<u64, u32>> = if ns > 1 {
        (0..ns).map(|_| FxHashMap::default()).collect()
    } else {
        Vec::new()
    };
    let mut prof_tot: Vec<u32> = if use_tl_prof { vec![0u32; nn * ns] } else { Vec::new() };
    for (p, sparts, tlp) in parts {
        if use_tl_prof {
            for (dst, &src) in prof_tot.iter_mut().zip(tlp.iter()) {
                *dst += src;
            }
        }
        if links_fx.is_empty() {
            links_fx = p;
        } else {
            for (k, v) in p {
                *links_fx.entry(k).or_insert(0) += v;
            }
        }
        if ns > 1 {
            for (s, sm) in sparts.into_iter().enumerate() {
                if sample_links_fx[s].is_empty() {
                    sample_links_fx[s] = sm;
                } else {
                    for (k, v) in sm {
                        *sample_links_fx[s].entry(k).or_insert(0) += v;
                    }
                }
            }
        }
    }
    let mut links: HashMap<u64, u32> = HashMap::with_capacity(links_fx.len());
    links.extend(links_fx);
    let sample_links: Vec<HashMap<u64, u32>> = if ns > 1 {
        sample_links_fx.into_iter().map(|m| { let mut hm = HashMap::with_capacity(m.len()); hm.extend(m); hm }).collect()
    } else {
        vec![links.clone()]
    };
    let prof: Vec<Vec<f32>> = if use_tl_prof {
        (0..nn).map(|n| (0..ns).map(|s| prof_tot[n * ns + s] as f32).collect()).collect()
    } else {
        (0..nn).map(|n| (0..ns).map(|s| prof_at[n * ns + s].load(Relaxed) as f32).collect()).collect()
    };
    eprintln!("[map] {} link keys", links.len());
    Mapped { prof, links, sample_links, bp_prof: Vec::new() }
}

#[derive(Clone)]
pub struct Path {
    pub nodes: Vec<(u32, bool)>,
    pub why: Vec<u8>,
    pub ovl: Vec<u32>,
    pub prof: Vec<f64>,
    pub eff: f64,
    pub circular: bool,
    pub emb_acc: Vec<f32>,
    pub emb_w: f64,
    pub bin_acc: HashMap<i32, f32>,
    pub bin_w: f32,
}

#[derive(Clone, Copy)]
pub struct Params {
    pub seed_min: usize,
    pub claim_min: usize,
    pub link_window: usize,
    pub phi: f64,
    pub dev_delta: f64,
    pub link_min: f64,
    pub link_ratio: f64,
    pub max_exc: usize,
    pub scaffold: bool,
    pub dedup_claimed: bool,
    pub trim_overhang: bool,
    pub local_bin: bool,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub dead: usize,
    pub amb: usize,
    pub link_conflict: usize,
    pub claimed_stop: usize,
    pub merged: usize,
    pub by_link: usize,
    pub by_prof: usize,
    pub by_tip: usize,
    pub single: usize,
    pub loops: usize,
    pub excursion: usize,
    pub jumps: usize,
    pub jump_noovl: usize,
    pub by_softflow: usize,
    pub soft_veto_cov: usize,
    pub soft_veto_emb: usize,
    pub soft_veto_bin: usize,
}

pub struct Extender<'a> {
    pub g: &'a Graph,
    pub m: &'a Mapped,
    pub sf: &'a SoftFlowData,
    pub p: Params,
    pub read_len: usize,
    pub claimed: Vec<u32>,
    pub used: Vec<u32>,
    pub paths: Vec<Option<Path>>,
    pub st: Stats,
    pub elinks: Vec<Vec<(u32, u32)>>,
}

impl<'a> Extender<'a> {
    fn eff(&self, w: usize) -> f64 {
        self.g.nodes[w].nk as f64 + (self.read_len as f64 - self.g.k as f64).max(0.0)
    }
    fn touches(&self, w: usize) -> f64 {
        self.m.prof[w].iter().map(|&x| x as f64).sum()
    }
    /// multiplicity of w relative to the path profile, and Poisson deviance of w's sample profile
    fn mult_dev(&self, path: &Path, w: usize) -> (f64, f64) {
        let ew = self.eff(w);
        let ptot: f64 = path.prof.iter().sum::<f64>() / path.eff.max(1.0);
        let wtot = self.touches(w) / ew;
        let m = if ptot > 0.0 { (wtot / ptot).round().max(1.0) } else { 1.0 };
        let mut d = 0.0;
        for (s, &y) in self.m.prof[w].iter().enumerate() {
            let y = y as f64;
            let r = (path.prof[s] + 0.5) / path.eff.max(1.0);
            let mu = m * r * ew;
            d += if y > 0.0 { y * (y / mu).ln() - (y - mu) } else { mu };
        }
        (m, 2.0 * d / self.p.phi)
    }
    fn is_tip(&self, w: usize, rev: bool) -> bool {
        self.g.adj[exit_end(w as u32, rev) as usize].is_empty() && self.g.nodes[w].len() < 3 * self.g.k
    }
    fn link_support(&self, path: &Path, w: u32, rev: bool) -> f64 {
        let ent = entry_end(w, rev);
        let mut tot = 0.0;
        let mut span = 0usize;
        for &(n, r) in path.nodes.iter().rev() {
            if let Some(&v) = self.m.links.get(&lkey(exit_end(n, r), ent)) {
                tot += v as f64;
            }
            span += self.g.nodes[n as usize].len() - (self.g.k - 1);
            if span >= self.p.link_window {
                break;
            }
        }
        tot
    }

    fn add_prof(path: &mut Path, prof: &[f32], eff: f64) {
        for (a, &b) in path.prof.iter_mut().zip(prof) {
            *a += b as f64;
        }
        path.eff += eff;
    }

    fn add_sf(&self, path: &mut Path, u: usize) {
        if !self.sf.active() {
            return;
        }
        let wlen = self.g.nodes[u].len() as f64;
        if self.sf.has_emb && !self.sf.emb[u].is_empty() && self.g.nodes[u].len() >= 500 {
            if path.emb_acc.is_empty() {
                path.emb_acc = vec![0.0f32; self.sf.dim];
            }
            let wf = wlen as f32;
            for (a, &b) in path.emb_acc.iter_mut().zip(self.sf.emb[u].iter()) {
                *a += b * wf;
            }
            path.emb_w += wlen;
        }
        if self.sf.has_bins && self.sf.bins[u].is_assigned() && self.g.nodes[u].len() >= 500 {
            let wf = wlen as f32;
            for &(bid, p) in &self.sf.bins[u].probs {
                *path.bin_acc.entry(bid).or_insert(0.0) += p * wf;
            }
            path.bin_w += wf;
        }
    }

    fn path_soft_probs(path: &Path) -> Vec<(i32, f32)> {
        if path.bin_w <= 1e-6 || path.bin_acc.is_empty() {
            return Vec::new();
        }
        let mut v: Vec<(i32, f32)> = path
            .bin_acc
            .iter()
            .map(|(&b, &s)| (b, s / path.bin_w))
            .filter(|&(_, p)| p > 1e-4)
            .collect();
        v.sort_by_key(|&(b, _)| b);
        v
    }

    /// Bounded deterministic lookahead (up to 4 linear hops / 3 kb) to fetch (emb, soft_bins)
    /// when immediate fork exit unitig w is short (< 1 kb, unembedded).
    fn lookahead_sf(&self, w: u32, rev: bool) -> (Option<&[f32]>, Option<&[(i32, f32)]>) {
        let mut cur = w;
        let mut crev = rev;
        let mut best_emb: Option<&[f32]> = None;
        let mut best_bin: Option<&[(i32, f32)]> = None;
        let mut span = 0usize;
        for _ in 0..4 {
            let ui = cur as usize;
            if best_emb.is_none() && self.sf.has_emb && !self.sf.emb[ui].is_empty() {
                best_emb = Some(&self.sf.emb[ui]);
            }
            if best_bin.is_none() && self.sf.has_bins && self.sf.bins[ui].is_assigned() {
                best_bin = Some(&self.sf.bins[ui].probs);
            }
            if (best_emb.is_some() || !self.sf.has_emb) && (best_bin.is_some() || !self.sf.has_bins) {
                break;
            }
            span += self.g.nodes[ui].len();
            if span >= 3000 {
                break;
            }
            let ex = exit_end(cur, crev) as usize;
            if self.g.adj[ex].len() != 1 {
                break;
            }
            let nb = self.g.adj[ex][0];
            cur = nb >> 1;
            crev = (nb & 1) == 1;
        }
        (best_emb, best_bin)
    }

    fn max_log_cov_diff(&self, path: &Path, w: usize) -> f64 {
        let rl = self.read_len as f64;
        let ew = self.eff(w);
        let pe = path.eff.max(1.0);
        let mut mdiff = 0.0f64;
        for (s, &y) in self.m.prof[w].iter().enumerate() {
            let dp = path.prof[s] / pe * rl;
            let dw = (y as f64) / ew * rl;
            if dp.max(dw) >= 2.0 {
                let d = ((dp + 0.5) / (dw + 0.5)).ln().abs();
                if d > mdiff {
                    mdiff = d;
                }
            }
        }
        mdiff
    }

    /// Conjunction (AND) SoftFlow evaluation between path and candidate (w, rev):
    /// returns (veto_code, joint_score_opt) where veto_code: 0=ok, 1=cov, 2=emb, 3=bin.
    fn eval_sf_cand(&self, path: &Path, w: u32, rev: bool, check_cov_veto: bool) -> (u8, Option<f64>) {
        if !self.sf.active() {
            return (0, None);
        }
        let wi = w as usize;
        let (m, _) = self.mult_dev(path, wi);
        // 1) Coverage-flow conjunction veto on single-copy targets (protects 99%-ANI sister strains!)
        if check_cov_veto && m <= 1.0 && self.max_log_cov_diff(path, wi) > 0.65 {
            return (1, None);
        }
        let (c_emb, c_bin) = self.lookahead_sf(w, rev);
        let mut cos_opt: Option<f64> = None;
        if self.sf.has_emb && path.emb_w > 0.0 {
            if let Some(eb) = c_emb {
                if let Some(c) = emb_cos(&path.emb_acc, eb) {
                    if c < 0.25 {
                        return (2, None);
                    }
                    cos_opt = Some(c as f64);
                }
            }
        }
        let mut ps_opt: Option<f64> = None;
        if self.sf.has_bins && path.bin_w > 0.0 {
            if let Some(cb) = c_bin {
                let pq = Self::path_soft_probs(path);
                let pmax = pq.iter().map(|&(_, p)| p).fold(0.0f32, f32::max);
                let cmax = cb.iter().map(|&(_, p)| p).fold(0.0f32, f32::max);
                if let Some(ps) = soft_p_same(&pq, cb) {
                    if pmax >= 0.70 && cmax >= 0.70 && ps < 0.15 {
                        return (3, None);
                    }
                    ps_opt = Some(ps as f64);
                }
            }
        }
        let score = match (cos_opt, ps_opt) {
            (Some(c), Some(p)) => Some(0.5 * c + 0.5 * p),
            (Some(c), None) => Some(c),
            (None, Some(p)) => Some(p),
            (None, None) => None,
        };
        (0, score)
    }

    /// choose the next node from the path end; None = stop
    fn choose(&mut self, path: &Path) -> Option<(u32, bool, u8, u32)> {
        let &(n, r) = path.nodes.last().unwrap();
        let ex = exit_end(n, r) as usize;
        let mut cands: Vec<(u32, bool)> = self.g.adj[ex]
            .iter()
            .map(|&b| (b >> 1, b & 1 == 1))
            .filter(|&(w, _)| self.g.nodes[w as usize].alive)
            .collect();
        let k1 = (self.g.k - 1) as u32;
        if cands.is_empty() {
            if let Some((w, rv, o)) = self.jump(path) {
                self.st.jumps += 1;
                return Some((w, rv, b'J', o));
            }
            self.st.dead += 1;
            return None;
        }
        if cands.len() > 1 {
            let nt: Vec<(u32, bool)> = cands.iter().copied().filter(|&(w, rv)| !self.is_tip(w as usize, rv)).collect();
            if !nt.is_empty() && nt.len() < cands.len() {
                cands = nt;
                if cands.len() == 1 {
                    self.st.by_tip += 1;
                    return Some((cands[0].0, cands[0].1, b'T', k1));
                }
            }
        }
        if cands.len() == 1 {
            self.st.single += 1;
            return Some((cands[0].0, cands[0].1, b'S', k1));
        }
        let mut lk: Vec<(f64, usize)> = cands.iter().enumerate().map(|(i, &(w, rv))| (self.link_support(path, w, rv), i)).collect();
        lk.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(cands[a.1].cmp(&cands[b.1])));
        let tot: f64 = lk.iter().map(|x| x.0).sum();
        let conflict = tot >= 2.0 * self.p.link_min;
        if lk[0].0 >= self.p.link_min && lk[0].0 >= self.p.link_ratio * lk[1].0.max(0.5) {
            let c = cands[lk[0].1];
            // When SoftFlow is active, veto weak PE links if embeddings/soft-bins strongly contradict
            if self.sf.active() && lk[0].0 < 6.0 {
                let (vc, _) = self.eval_sf_cand(path, c.0, c.1, false);
                if vc == 2 {
                    self.st.soft_veto_emb += 1;
                    return None;
                } else if vc == 3 {
                    self.st.soft_veto_bin += 1;
                    return None;
                }
            }
            self.st.by_link += 1;
            return Some((c.0, c.1, b'L', k1));
        }

        // Guard: in metagenome mode, do NOT guess with by_prof alone when exiting a >=1.8x high-copy repeat.
        // If SoftFlow (--unitig-emb / --soft-bins) is active, evaluate joint Conjunction + Uniqueness-Margin (>=0.18).
        let path_cov = (path.prof.iter().sum::<f64>() / path.eff.max(1.0)).max(1e-9);
        let cur_ratio = self.touches(n as usize) / self.eff(n as usize) / path_cov;
        if !self.p.local_bin && cur_ratio >= 1.8 {
            if self.sf.active() {
                if let Some((w, rv)) = self.choose_softflow(path, &cands, &lk, conflict) {
                    self.st.by_softflow += 1;
                    return Some((w, rv, b'E', k1));
                }
            }
            if conflict {
                self.st.link_conflict += 1;
            } else {
                self.st.amb += 1;
            }
            return None;
        }
        // links indecisive: multi-sample depth profile decides (plus SoftFlow emb/bin conjunction guard if active)
        let mut dv: Vec<(f64, usize)> = cands.iter().enumerate().map(|(i, &(w, _))| (self.mult_dev(path, w as usize).1, i)).collect();
        dv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(cands[a.1].cmp(&cands[b.1])));
        let ns = self.m.prof[0].len() as f64;
        if dv[1].0 - dv[0].0 >= self.p.dev_delta && dv[0].0 <= 4.0 * ns + 20.0 {
            let li = lk.iter().find(|x| x.1 == dv[0].1).unwrap().0;
            if !conflict || li >= 0.25 * lk[0].0 {
                let c = cands[dv[0].1];
                if self.sf.active() {
                    let (vc, _) = self.eval_sf_cand(path, c.0, c.1, false);
                    if vc == 2 {
                        self.st.soft_veto_emb += 1;
                        return None;
                    } else if vc == 3 {
                        self.st.soft_veto_bin += 1;
                        return None;
                    }
                }
                self.st.by_prof += 1;
                return Some((c.0, c.1, b'P', k1));
            }
        }
        // Fallback when depth profile was indecisive: try SoftFlow joint embedding+soft-bin uniqueness margin
        if self.sf.active() {
            if let Some((w, rv)) = self.choose_softflow(path, &cands, &lk, conflict) {
                self.st.by_softflow += 1;
                return Some((w, rv, b'E', k1));
            }
        }
        if conflict {
            self.st.link_conflict += 1;
        } else {
            self.st.amb += 1;
        }
        None
    }

    /// SoftFlow-EM Conjunction (AND) + Uniqueness-Margin (>=0.18) + Unscored-Sibling Guard (#282)
    /// Never blindly skips an unvetoed unembedded sibling (<1kb), and never guesses between two
    /// same-bin intra-genome repeat exits without PE disambiguation (preserves id999!).
    fn choose_softflow(
        &mut self,
        path: &Path,
        cands: &[(u32, bool)],
        lk: &[(f64, usize)],
        conflict: bool,
    ) -> Option<(u32, bool)> {
        let mut scored: Vec<(f64, usize)> = Vec::new();
        let mut n_unvetoed_unscored = 0usize;
        for (i, &(w, rv)) in cands.iter().enumerate() {
            let (vc, sc) = self.eval_sf_cand(path, w, rv, true);
            match vc {
                1 => {
                    self.st.soft_veto_cov += 1;
                    continue;
                }
                2 => {
                    self.st.soft_veto_emb += 1;
                    continue;
                }
                3 => {
                    self.st.soft_veto_bin += 1;
                    continue;
                }
                _ => {}
            }
            if let Some(s) = sc {
                scored.push((s, i));
            } else {
                n_unvetoed_unscored += 1;
            }
        }
        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(cands[a.1].cmp(&cands[b.1])));
        let best_s = scored[0].0;
        let best_i = scored[0].1;
        let second_s = if scored.len() >= 2 { scored[1].0 } else { 0.0 };

        // Check if PE links cleanly disambiguate best_i (PE >= 2 && >= 3 * PE_second)
        let pe_best = lk.iter().find(|x| x.1 == best_i).map(|x| x.0).unwrap_or(0.0);
        let pe_other_max = lk
            .iter()
            .filter(|x| x.1 != best_i)
            .map(|x| x.0)
            .fold(0.0f64, f64::max);
        let pe_disamb = pe_best >= 2.0 && pe_best >= 3.0 * pe_other_max.max(0.5);

        // Guard 1: If any unvetoed sibling lacked an embedding/soft-bin (<1kb), NEVER skip it unless PE proves best_i!
        if n_unvetoed_unscored > 0 && !pe_disamb {
            return None;
        }
        // Guard 2: Minimum quality + strict Uniqueness-Margin (>=0.18) across scored siblings
        if best_s < 0.60 {
            return None;
        }
        if scored.len() >= 2 {
            // If both top siblings belong to the same bin/cluster (second_s >= 0.65), NEVER guess without PE!
            if second_s >= 0.65 && !pe_disamb {
                return None;
            }
            if best_s - second_s < 0.18 && !pe_disamb {
                return None;
            }
        }
        if conflict && pe_best < 0.25 * lk[0].0 {
            return None;
        }
        Some(cands[best_i])
    }

    /// dead end: jump to the node most strongly pair-linked from the last ~1 kb of the path, if its start
    /// overlaps the path end exactly by 25..k-1 bp
    fn jump(&mut self, path: &Path) -> Option<(u32, bool, u32)> {
        let mut acc: HashMap<(u32, bool), u32> = HashMap::new();
        let mut span = 0usize;
        let inpath: std::collections::HashSet<u32> = path.nodes.iter().map(|x| x.0).collect();
        for &(n, r) in path.nodes.iter().rev() {
            for &(f, c) in &self.elinks[exit_end(n, r) as usize] {
                let w = f >> 1;
                if inpath.contains(&w) {
                    continue;
                }
                *acc.entry((w, f & 1 == 1)).or_insert(0) += c;
            }
            span += self.g.nodes[n as usize].len() - (self.g.k - 1);
            if span >= 1000 {
                break;
            }
        }
        let mut v: Vec<((u32, bool), u32)> = acc.into_iter().collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let (best, bc) = v[0];
        let sc = if v.len() > 1 { v[1].1 } else { 0 };
        if bc < 3 || bc < 3 * sc {
            return None;
        }
        // Multi-sample profile sanity check against cross-genome PE jumps
        let ns_f = self.m.prof[0].len() as f64;
        if !self.g.nodes[best.0 as usize].alive {
            return None;
        }
        let (_, jdev) = self.mult_dev(path, best.0 as usize);
        if jdev > 6.0 * ns_f + 35.0 {
            return None;
        }
        if self.sf.active() {
            let (vc, _) = self.eval_sf_cand(path, best.0, best.1, true);
            if vc != 0 {
                match vc {
                    1 => self.st.soft_veto_cov += 1,
                    2 => self.st.soft_veto_emb += 1,
                    _ => self.st.soft_veto_bin += 1,
                }
                return None;
            }
        }
        // overlap check between the path tail and the candidate head (exact 15..29bp + <=1 mm/50bp for >=30bp)
        let &(ln, lr) = path.nodes.last().unwrap();
        let tail = self.g.oseq(ln as usize, lr);
        let head = self.g.oseq(best.0 as usize, best.1);
        let maxo = (self.g.k - 1).min(tail.len()).min(head.len());
        for o in (15..=maxo).rev() {
            let max_mm = if o < 30 { 0 } else { (o / 50).max(1) };
            let mm = tail[tail.len() - o..].iter().zip(&head[..o]).filter(|(a, b)| a != b).count();
            if mm <= max_mm {
                return Some((best.0, best.1, o as u32));
            }
        }
        self.st.jump_noovl += 1;
        if self.p.scaffold {
            // scaffold with a 10-N gap (pair-supported order and orientation)
            return Some((best.0, best.1, GAP));
        }
        None
    }

    fn try_merge(&mut self, pid: usize, path: &mut Path, w: u32, rev: bool, jo: u32) -> bool {
        let q = self.claimed[w as usize] as usize;
        if q == pid || q >= self.paths.len() || self.paths[q].is_none() {
            return false;
        }
        let qp = self.paths[q].as_ref().unwrap();
        let (add, addo): (Vec<(u32, bool)>, Vec<u32>) = if qp.nodes.first() == Some(&(w, rev)) {
            let mut o = qp.ovl.clone();
            o[0] = jo;
            (qp.nodes.clone(), o)
        } else if qp.nodes.last() == Some(&(w, !rev)) {
            let n = qp.ovl.len();
            let mut o = vec![jo];
            for i in (1..n).rev() {
                o.push(qp.ovl[i]);
            }
            (qp.nodes.iter().rev().map(|&(a, b)| (a, !b)).collect(), o)
        } else {
            return false;
        };
        let qp = self.paths[q].take().unwrap();
        path.nodes.extend_from_slice(&add);
        path.ovl.extend_from_slice(&addo);
        path.why.push(b'M');
        path.why.extend(std::iter::repeat(b'q').take(add.len() - 1));
        for (a, b) in path.prof.iter_mut().zip(qp.prof.iter()) {
            *a += *b;
        }
        path.eff += qp.eff;
        for &(x, _) in &add {
            if self.claimed[x as usize] == q as u32 {
                self.claimed[x as usize] = pid as u32;
            }
        }
        true
    }

    fn extend(&mut self, pid: usize, path: &mut Path) {
        let mut visits: HashMap<u32, u32> = HashMap::new();
        for &(n, _) in &path.nodes {
            *visits.entry(n).or_insert(0) += 1;
        }
        // excursion guard (last_cov: ratio < 2.5) + duplicate-overhang guard (last_fresh: first-emission node)
        let mut last_cov = path.nodes.len();
        let mut last_fresh = path.nodes.len();
        let mut exc = 0usize;
        let mut cut = false;
        loop {
            let (w, rev, why, ov) = match self.choose(path) {
                Some(x) => x,
                None => break,
            };
            let wi = w as usize;
            let (m, _) = self.mult_dev(path, wi);
            let ratio = self.touches(wi) / self.eff(wi) / (path.prof.iter().sum::<f64>() / path.eff.max(1.0)).max(1e-9);
            let is_core_shared = self.p.local_bin
                && (m > 1.35 || ratio > 1.35 || self.g.adj[2 * wi].len() >= 2 || self.g.adj[2 * wi + 1].len() >= 2);
            let cl = self.claimed[wi];
            let blocked_by_claim = if self.p.local_bin {
                cl != u32::MAX && !is_core_shared
            } else {
                cl != u32::MAX && (m <= 1.0 || (self.p.dedup_claimed && self.g.nodes[wi].len() >= 3000))
            };
            if blocked_by_claim {
                if cl as usize == pid {
                    if path.nodes.first() == Some(&(w, rev)) && why != b'J' {
                        let ovls_slice = if path.ovl.len() > 1 { &path.ovl[1..] } else { &[] };
                        if crate::m3_m5::verify_circular_replicon(
                            self.g,
                            self.m,
                            &self.elinks,
                            &path.nodes,
                            ovls_slice,
                            self.read_len as f64,
                            0.0,
                        ) {
                            path.circular = true;
                        }
                    }
                    self.st.loops += 1;
                    break;
                }
                if m <= 1.0 && self.try_merge(pid, path, w, rev, ov) {
                    self.st.merged += 1;
                    return;
                } else {
                    self.st.claimed_stop += 1;
                }
                break;
            }
            let v = visits.entry(w).or_insert(0);
            *v += 1;
            let max_v = if self.g.nodes[wi].len() >= 1000 { 1 } else { 2 };
            if *v > max_v {
                self.st.loops += 1;
                break;
            }
            if ratio < 2.5 || is_core_shared {
                last_cov = path.nodes.len() + 1;
                exc = 0;
            } else {
                exc += self.g.nodes[wi].len() - (self.g.k - 1);
                if exc > self.p.max_exc {
                    self.st.excursion += 1;
                    cut = true;
                    break;
                }
            }
            if self.used[wi] == 0 {
                last_fresh = path.nodes.len() + 1;
            }
            path.nodes.push((w, rev));
            path.why.push(why);
            path.ovl.push(ov);
            self.used[wi] += 1;
            if !is_core_shared && m <= 1.0 && ratio < 1.6 && self.g.nodes[wi].len() >= self.p.claim_min && cl == u32::MAX {
                self.claimed[wi] = pid as u32;
            }
            if !is_core_shared && m <= 1.0 && self.g.nodes[wi].len() >= 2 * self.g.k {
                let e = self.eff(wi);
                Self::add_prof(path, &self.m.prof[wi], e);
                self.add_sf(path, wi);
            }
        }
        // 1) Excursion cut: drop trailing copy>=2 nodes after last_cov
        // 2) Duplicate-overhang trim: on non-circular stop, drop ONLY trailing ALREADY-USED (used>1) overhangs after last_fresh
        //    so every fresh unitig is kept ONCE (zero genome DNA loss!) while eliminating duplicate tails on Path 2+.
        let trim_to = if cut {
            Some(last_cov)
        } else if self.p.trim_overhang && !path.circular && last_fresh < path.nodes.len() && last_fresh >= 1 {
            // Length-preserving duplicate-overhang trim: only trim trailing used>0 overhang if fresh prefix >= 1050 bp
            // so ZERO >=1 kb contigs shrink below 1,000 bp while eliminating long duplicate repeat tails!
            let mut fresh_bp = self.g.nodes[path.nodes[0].0 as usize].len();
            for j in 1..last_fresh {
                let ov = path.ovl[j];
                let nl = self.g.nodes[path.nodes[j].0 as usize].len();
                fresh_bp += if ov == GAP { 10 + nl } else { nl.saturating_sub(ov as usize) };
            }
            if fresh_bp >= 1050 { Some(last_fresh) } else { None }
        } else {
            None
        };
        if let Some(tpos) = trim_to {
            if tpos < path.nodes.len() && tpos >= 1 {
                for &(n, _) in &path.nodes[tpos..] {
                    let ni = n as usize;
                    self.used[ni] = self.used[ni].saturating_sub(1);
                    if self.claimed[ni] == pid as u32 {
                        self.claimed[ni] = u32::MAX;
                    }
                }
                path.nodes.truncate(tpos);
                path.why.truncate(tpos);
                path.ovl.truncate(tpos);
            }
        }
    }

    fn seed_is_repeat(&self, u: usize) -> bool {
        let cu = self.g.nodes[u].cov();
        if self.p.local_bin {
            for side in 0..2 {
                let a = &self.g.adj[2 * u + side];
                if a.len() >= 2 {
                    let n_sig = a.iter().filter(|&&b| self.g.nodes[b as usize >> 1].cov() >= 0.10 * cu).count();
                    if n_sig >= 2 {
                        return true;
                    }
                }
            }
            return false;
        }
        for side in 0..2 {
            let a = &self.g.adj[2 * u + side];
            if a.len() < 2 {
                return false;
            }
            if a.iter().any(|&b| self.g.nodes[b as usize >> 1].cov() > 0.75 * cu) {
                return false;
            }
        }
        true
    }

    pub fn run(&mut self) {
        let n = self.g.nodes.len();
        let mut order: Vec<usize> = (0..n).filter(|&u| self.g.nodes[u].alive && self.g.nodes[u].len() >= self.p.seed_min).collect();
        order.sort_by_key(|&u| (std::cmp::Reverse(self.g.nodes[u].len()), u));
        let ns = self.m.prof[0].len();
        for u in order {
            if !self.g.nodes[u].alive || self.claimed[u] != u32::MAX || self.used[u] > 0 || self.seed_is_repeat(u) {
                continue;
            }
            let pid = self.paths.len();
            self.paths.push(None);
            self.claimed[u] = pid as u32;
            self.used[u] += 1;
            let mut path = Path {
                nodes: vec![(u as u32, false)],
                why: vec![b'*'],
                ovl: vec![0],
                prof: vec![0.0; ns],
                eff: 0.0,
                circular: false,
                emb_acc: Vec::new(),
                emb_w: 0.0,
                bin_acc: HashMap::new(),
                bin_w: 0.0,
            };
            let e = self.eff(u);
            Self::add_prof(&mut path, &self.m.prof[u], e);
            self.add_sf(&mut path, u);
            self.extend(pid, &mut path);
            if !path.circular {
                path.nodes.reverse();
                path.why.reverse();
                let n = path.ovl.len();
                let mut o = vec![0u32];
                for i in (1..n).rev() {
                    o.push(path.ovl[i]);
                }
                path.ovl = o;
                for x in path.nodes.iter_mut() {
                    x.1 = !x.1;
                }
                self.extend(pid, &mut path);
            }
            self.paths[pid] = Some(path);
        }
        eprintln!("[paths] {:?}", self.st);
    }

    /// path sequence split at scaffold gaps
    pub fn path_segments(&self, path: &Path) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut s: Vec<u8> = Vec::new();
        for (i, &(n, r)) in path.nodes.iter().enumerate() {
            let x = self.g.oseq(n as usize, r);
            if i == 0 {
                s.extend_from_slice(&x);
            } else if path.ovl[i] == GAP {
                out.push(std::mem::take(&mut s));
                s.extend_from_slice(&x);
            } else {
                s.extend_from_slice(&x[path.ovl[i] as usize..]);
            }
        }
        out.push(s);
        out
    }

    pub fn path_segment_ranges(&self, path: &Path) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut st = 0usize;
        for i in 1..path.nodes.len() {
            if path.ovl[i] == GAP {
                out.push((st, i));
                st = i;
            }
        }
        out.push((st, path.nodes.len()));
        out
    }

    pub fn path_seq(&self, path: &Path) -> Vec<u8> {
        let mut s = Vec::new();
        for (i, &(n, r)) in path.nodes.iter().enumerate() {
            let x = self.g.oseq(n as usize, r);
            if i == 0 {
                s.extend_from_slice(&x);
            } else if path.ovl[i] == GAP {
                s.extend(std::iter::repeat(4u8).take(10));
                s.extend_from_slice(&x);
            } else {
                s.extend_from_slice(&x[path.ovl[i] as usize..]);
            }
        }
        s
    }
}
