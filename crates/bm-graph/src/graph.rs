// Bidirected node graph over unitigs. Node-end e = 2*id + side (0 = start, 1 = end).
// An entry b in adj[a] links end a to end b: (u,1)-(v,0) means u then v forward; (u,1)-(v,1) means u then rc(v).
use crate::io::{par_fold, par_sort_by, FxHashMap, Reads};
use crate::peel::FastU64Map;
use crate::kmer::{rc_codes, Kctx, Km, Okm};
use crate::table::FTable;
use crate::unitig::UGraph;

pub struct Node {
    pub seq: Vec<u8>,
    pub sum: f64,
    pub nk: u32,
    pub alive: bool,
    pub prof: Vec<f32>,
}

impl Node {
    #[inline]
    pub fn cov(&self) -> f64 {
        self.sum / self.nk.max(1) as f64
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.seq.len()
    }
}

pub struct Graph {
    pub k: usize,
    pub nodes: Vec<Node>,
    pub adj: Vec<Vec<u32>>,
    /// unitig -> (node, offset, flip); node == u32::MAX when deleted
    pub uloc: Vec<(u32, u32, bool)>,
    pub unk: Vec<u32>,
}

pub fn build_graph<const N: usize>(t: &FTable<N>, ug: &mut UGraph, threads: usize) -> Graph {
    let k = t.k;
    let c = Kctx::new(k);
    let unitigs = std::mem::take(&mut ug.unitigs);
    let n = unitigs.len();

    // Compact endpoint index: maps (gid << 1 | entry_orient) -> target_end (2*v or 2*v+1).
    // Uses ~16 B * 2*n (~64 MB for 4M unitigs) instead of 5.3 GB ug.info, and runs fully in parallel!
    let ep_parts: Vec<Vec<(u64, u32)>> = par_fold(n, 4096, threads, Vec::new, |out, a, b| {
        for u in a..b {
            let s = &unitigs[u].seq;
            let f0 = Km::<N>::from_codes(&s[..k], &c);
            let first = Okm { f: f0, r: f0.revcomp(&c) };
            let (k0, o0) = first.canon();
            if let Some(g0) = t.lookup(&k0) {
                out.push((((g0 as u64) << 1) | o0 as u64, (2 * u) as u32));
            }
            let f1 = Km::<N>::from_codes(&s[s.len() - k..], &c);
            let last_rev = Okm { f: f1, r: f1.revcomp(&c) }.flip();
            let (k1, o1) = last_rev.canon();
            if let Some(g1) = t.lookup(&k1) {
                out.push((((g1 as u64) << 1) | o1 as u64, (2 * u + 1) as u32));
            }
        }
    });
    let mut ep_map: Vec<(u64, u32)> = Vec::with_capacity(2 * n);
    for p in ep_parts {
        ep_map.extend(p);
    }
    par_sort_by(&mut ep_map, threads, &|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * n];
    let adj_ptr = adj.as_mut_ptr() as usize;
    let ep_ref = &ep_map;
    let bad: usize = par_fold(n, 4096, threads, || 0usize, |bad_loc, a, b| {
        let adj_sl = unsafe { std::slice::from_raw_parts_mut(adj_ptr as *mut Vec<u32>, 2 * n) };
        let mut lookup_ends = |x: &Okm<N>, adjv: &mut Vec<u32>| {
            let (key, o) = x.canon();
            let (s_idx, slot, _) = match t.lookup_shard_slot(&key) {
                Some(v) => v,
                None => return,
            };
            let a_bits = t.adj_at_shard(s_idx, slot);
            let ob = if o == 0 {
                a_bits & 15
            } else {
                let p = a_bits >> 4;
                ((p & 1) << 3) | ((p & 2) << 1) | ((p & 4) >> 1) | ((p & 8) >> 3)
            };
            for bb in 0..4u8 {
                if ob & (1 << bb) == 0 {
                    continue;
                }
                let y = x.next(bb, &c);
                let (ky, oy) = y.canon();
                let gy = match t.lookup(&ky) {
                    Some(g) => g,
                    None => continue,
                };
                let qk = ((gy as u64) << 1) | oy as u64;
                match ep_ref.binary_search_by_key(&qk, |e| e.0) {
                    Ok(idx) => adjv.push(ep_ref[idx].1),
                    Err(_) => *bad_loc += 1,
                }
            }
        };
        for u in a..b {
            let s = &unitigs[u].seq;
            let f1 = Km::<N>::from_codes(&s[s.len() - k..], &c);
            let last = Okm { f: f1, r: f1.revcomp(&c) };
            let mut v1 = Vec::new();
            lookup_ends(&last, &mut v1);
            let f0 = Km::<N>::from_codes(&s[..k], &c);
            let first = Okm { f: f0, r: f0.revcomp(&c) }.flip();
            let mut v0 = Vec::new();
            lookup_ends(&first, &mut v0);
            adj_sl[2 * u] = v0;
            adj_sl[2 * u + 1] = v1;
        }
    })
    .into_iter()
    .sum();
    drop(ep_map);

    if bad > 0 {
        eprintln!("[graph k={}] {} inconsistent edges skipped", k, bad);
    }
    let unk: Vec<u32> = unitigs.iter().map(|u| u.nk).collect();
    let nodes: Vec<Node> = unitigs
        .into_iter()
        .map(|u| Node { seq: u.seq, sum: u.sum as f64, nk: u.nk, alive: true, prof: Vec::new() })
        .collect();
    let uloc = (0..n).map(|i| (i as u32, 0u32, false)).collect();
    let mut g = Graph { k, nodes, adj, uloc, unk };
    g.symmetrize();
    g
}

impl Graph {

    /// Row-B k=31 live-component + paired-end dust pruning.
    /// Marks connected component C LIVE iff total_bp(C) >= live_bp || mean_k31_cov(C) >= live_cov.
    /// Dead components are marked alive=false (pruned from pseudo/junc fed to k=49), and
    /// reads.active_pair[p] is set to 1 iff either mate (R1 or R2) contains a 31-mer in any LIVE component.
    /// Callers MUST clear reads.active_pair before final map_reads/m0_map/readpaths.
    pub fn prune_k31_live_components_and_reads(
        &mut self,
        reads: &mut Reads,
        live_bp: usize,
        live_cov: f64,
        threads: usize,
        max_ram_gb: f64,
    ) {
        use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
        use std::time::Instant;
        if self.k != 31 {
            return;
        }
        let t0 = Instant::now();
        let n = self.nodes.len();
        let mut visited = vec![false; n];
        let mut queue: Vec<usize> = Vec::new();
        let mut comp_nodes: Vec<usize> = Vec::new();

        let mut n_comps_total = 0usize;
        let mut n_comps_live = 0usize;
        let mut n_nodes_alive = 0usize;
        let mut n_nodes_live = 0usize;
        let mut bp_total = 0usize;
        let mut bp_live = 0usize;
        let mut live_kmers = 0usize;

        for u in 0..n {
            if !self.nodes[u].alive || visited[u] {
                continue;
            }
            visited[u] = true;
            queue.clear();
            comp_nodes.clear();
            queue.push(u);
            let mut head = 0usize;
            while head < queue.len() {
                let cur = queue[head];
                head += 1;
                comp_nodes.push(cur);
                for side in 0..2 {
                    for &nb_e in &self.adj[2 * cur + side] {
                        let nb = (nb_e as usize) >> 1;
                        if nb < n && self.nodes[nb].alive && !visited[nb] {
                            visited[nb] = true;
                            queue.push(nb);
                        }
                    }
                }
            }
            n_comps_total += 1;
            n_nodes_alive += comp_nodes.len();
            let mut c_bp = 0usize;
            let mut c_sum = 0.0f64;
            let mut c_nk = 0u64;
            for &v in &comp_nodes {
                c_bp += self.nodes[v].seq.len();
                c_sum += self.nodes[v].sum;
                c_nk += self.nodes[v].nk as u64;
            }
            bp_total += c_bp;
            let mean_cov = c_sum / c_nk.max(1) as f64;
            if c_bp >= live_bp || mean_cov >= live_cov {
                n_comps_live += 1;
                n_nodes_live += comp_nodes.len();
                bp_live += c_bp;
                live_kmers += c_nk as usize;
            } else {
                for &v in &comp_nodes {
                    self.nodes[v].alive = false;
                }
            }
        }

        // Build 64-byte cache-line blocked 4-bit-per-key Bloom filter over all LIVE 31-mers.
        let max_nblk: usize = if max_ram_gb == 0.0 || max_ram_gb >= 14.0 {
            8_388_608 // 512 MB (4.29B bits)
        } else {
            4_194_304 // 256 MB (2.15B bits)
        };
        let nblk: usize = (live_kmers.saturating_mul(16) / 512).next_power_of_two().clamp(1024, max_nblk);
        let blk_mask = nblk - 1;
        let bf_at: Vec<AtomicU64> = (0..nblk * 8).map(|_| AtomicU64::new(0)).collect();
        let c = Kctx::new(31);
        let nodes_ref = &self.nodes;
        par_fold(n, 2048, threads, || (), |_, a, b| {
            for u in a..b {
                let nd = &nodes_ref[u];
                if !nd.alive || nd.seq.len() < 31 {
                    continue;
                }
                crate::table::for_kmers::<1, _>(&nd.seq, &c, |_, x| {
                    let key = x.canon().0;
                    let h = key.hash();
                    let blk = ((h as usize) & blk_mask) << 3;
                    unsafe {
                        bf_at.get_unchecked(blk + (((h >> 24) as usize) & 7)).fetch_or(1u64 << ((h >> 27) & 63), Relaxed);
                        bf_at.get_unchecked(blk + (((h >> 33) as usize) & 7)).fetch_or(1u64 << ((h >> 36) & 63), Relaxed);
                        bf_at.get_unchecked(blk + (((h >> 42) as usize) & 7)).fetch_or(1u64 << ((h >> 45) & 63), Relaxed);
                        bf_at.get_unchecked(blk + (((h >> 51) as usize) & 7)).fetch_or(1u64 << ((h >> 54) & 63), Relaxed);
                    }
                });
            }
        });
        let bf: Vec<u64> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(bf_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
        };
        let bf_ref = &bf;

        #[inline(always)]
        fn bf_has4(bf: &[u64], blk_mask: usize, h: u64) -> bool {
            let blk = ((h as usize) & blk_mask) << 3;
            unsafe {
                (((*bf.get_unchecked(blk + (((h >> 24) as usize) & 7)) >> ((h >> 27) & 63))
                    & (*bf.get_unchecked(blk + (((h >> 33) as usize) & 7)) >> ((h >> 36) & 63))
                    & (*bf.get_unchecked(blk + (((h >> 42) as usize) & 7)) >> ((h >> 45) & 63))
                    & (*bf.get_unchecked(blk + (((h >> 51) as usize) & 7)) >> ((h >> 54) & 63)))
                    & 1)
                    != 0
            }
        }

        #[inline]
        fn mate_hits_live(seq: &[u8], c: &Kctx, bf: &[u64], blk_mask: usize) -> bool {
            let l = seq.len();
            if l < 31 {
                return false;
            }
            let mut x = Okm::<1>::new();
            let mut valid = 0usize;
            for (idx, &b) in seq.iter().enumerate() {
                if b < 4 {
                    x.push(b, c);
                    valid += 1;
                    if valid >= 31 {
                        let pos = idx + 1 - 31;
                        let at_end = idx + 1 == l || unsafe { *seq.get_unchecked(idx + 1) >= 4 };
                        if (pos & 15) == 0 || at_end {
                            let key = if x.f <= x.r { x.f } else { x.r };
                            if bf_has4(bf, blk_mask, key.hash()) {
                                return true;
                            }
                        }
                    }
                } else {
                    valid = 0;
                    x = Okm::<1>::new();
                }
            }
            false
        }

        let nr = reads.n();
        let npairs = (nr + 1) / 2;
        let active_at: Vec<AtomicU8> = (0..npairs).map(|_| AtomicU8::new(0)).collect();
        let reads_ref: &Reads = reads;
        let active_cnts: Vec<usize> = par_fold(npairs, 4096, threads, || 0usize, |cnt, a, b| {
            let mut rb = Vec::with_capacity(256);
            for p in a..b {
                let r0 = p << 1;
                if !reads_ref.is_active(r0) {
                    continue;
                }
                reads_ref.get_into(r0, &mut rb);
                let mut keep = mate_hits_live(&rb, &c, bf_ref, blk_mask);
                if !keep {
                    let r1 = r0 + 1;
                    if r1 < nr {
                        reads_ref.get_into(r1, &mut rb);
                        keep = mate_hits_live(&rb, &c, bf_ref, blk_mask);
                    }
                }
                if keep {
                    active_at[p].store(1, Relaxed);
                    *cnt += 1;
                }
            }
        });
        let n_active_pairs: usize = active_cnts.into_iter().sum();
        let active: Vec<u8> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(active_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u8, v.len(), v.capacity())
        };
        reads.active_pair = active;

        eprintln!(
            "[k=31] live-comp-prune (bp>={} || cov>={:.1}): comps {}/{} ({:.1}%), nodes {}/{} ({:.1}% bp), active_pairs {}/{} ({:.1}%), bloom={} MB ({:.2}s)",
            live_bp,
            live_cov,
            n_comps_live,
            n_comps_total,
            100.0 * n_comps_live as f64 / n_comps_total.max(1) as f64,
            n_nodes_live,
            n_nodes_alive,
            100.0 * bp_live as f64 / bp_total.max(1) as f64,
            n_active_pairs,
            npairs,
            100.0 * n_active_pairs as f64 / npairs.max(1) as f64,
            (nblk * 64) >> 20,
            t0.elapsed().as_secs_f64()
        );
    }

    /// make adjacency symmetric (drop one-sided links)
    pub fn symmetrize(&mut self) {
        let n2 = self.adj.len();
        let mut drop = 0;
        for a in 0..n2 {
            let lst = std::mem::take(&mut self.adj[a]);
            let mut keep = Vec::with_capacity(lst.len());
            for &b in &lst {
                if self.adj[b as usize].contains(&(a as u32)) || b as usize == a {
                    if !keep.contains(&b) {
                        keep.push(b);
                    }
                } else {
                    drop += 1;
                }
            }
            self.adj[a] = keep;
        }
        // self.adj[a] was taken while checking a's own entry for self links (b == a), handled above
        if drop > 0 {
            eprintln!("[graph] dropped {} one-sided links", drop);
        }
    }

    pub fn n_edges(&self) -> usize {
        self.adj.iter().map(|a| a.len()).sum::<usize>() / 2
    }

    pub fn n_alive(&self) -> usize {
        self.nodes.iter().filter(|x| x.alive).count()
    }

    pub fn delete(&mut self, u: usize) {
        if !self.nodes[u].alive {
            return;
        }
        self.nodes[u].alive = false;
        for side in 0..2 {
            let a = 2 * u + side;
            let lst = std::mem::take(&mut self.adj[a]);
            for b in lst {
                if b as usize != a {
                    self.adj[b as usize].retain(|&x| x as usize != a);
                }
            }
        }
    }

    pub fn unlink(&mut self, a: usize, b: usize) {
        self.adj[a].retain(|&x| x as usize != b);
        self.adj[b].retain(|&x| x as usize != a);
    }

    /// node sequence in traversal orientation
    pub fn oseq(&self, u: usize, rev: bool) -> Vec<u8> {
        if rev {
            rc_codes(&self.nodes[u].seq)
        } else {
            self.nodes[u].seq.clone()
        }
    }

    /// merge unique-unique chains into single nodes; rebuilds ids
    pub fn compact(&mut self) {
        let n = self.nodes.len();
        let k1 = self.k - 1;
        let mut visited = vec![false; n];
        let mut new_nodes: Vec<Node> = Vec::new();
        let mut new_of_old: Vec<(u32, u32, bool)> = vec![(u32::MAX, 0, false); n];
        let mut end_map: Vec<u32> = vec![u32::MAX; 2 * n];
        let mut chains_ends: Vec<(u32, u32)> = Vec::new(); // old boundary ends (left, right) per new node
        for u in 0..n {
            if !self.nodes[u].alive || visited[u] {
                continue;
            }
            // walk left to chain start
            let (mut cur, mut exit) = (u, 0usize);
            loop {
                let e = 2 * cur + exit;
                if self.adj[e].len() != 1 {
                    break;
                }
                let b = self.adj[e][0] as usize;
                let (v, s) = (b >> 1, b & 1);
                if self.adj[b].len() != 1 || v == cur || v == u {
                    break;
                }
                cur = v;
                exit = s ^ 1;
            }
            // chain from cur, leaving through exit^1
            let mut chain: Vec<(usize, bool)> = vec![(cur, exit == 1)];
            visited[cur] = true;
            let left_end = 2 * cur + exit;
            let mut out_end = 2 * cur + (exit ^ 1);
            loop {
                if self.adj[out_end].len() != 1 {
                    break;
                }
                let b = self.adj[out_end][0] as usize;
                let (v, s) = (b >> 1, b & 1);
                if self.adj[b].len() != 1 || visited[v] {
                    break;
                }
                chain.push((v, s == 1));
                visited[v] = true;
                out_end = 2 * v + (s ^ 1);
            }
            let nid = new_nodes.len() as u32;
            let mut seq: Vec<u8> = Vec::new();
            let (mut sum, mut nk) = (0f64, 0u32);
            let mut prof: Vec<f32> = Vec::new();
            for (i, &(v, flip)) in chain.iter().enumerate() {
                let nd = &self.nodes[v];
                new_of_old[v] = (nid, nk, flip);
                let s = if flip { rc_codes(&nd.seq) } else { nd.seq.clone() };
                if i == 0 {
                    seq.extend_from_slice(&s);
                } else {
                    seq.extend_from_slice(&s[k1..]);
                }
                sum += nd.sum;
                nk += nd.nk;
                if !nd.prof.is_empty() {
                    if prof.is_empty() {
                        prof = vec![0.0; nd.prof.len()];
                    }
                    for (a, b) in prof.iter_mut().zip(nd.prof.iter()) {
                        *a += *b;
                    }
                }
            }
            end_map[left_end] = 2 * nid;
            end_map[out_end] = 2 * nid + 1;
            chains_ends.push((left_end as u32, out_end as u32));
            new_nodes.push(Node { seq, sum, nk, alive: true, prof });
        }
        let mut new_adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * new_nodes.len()];
        for (nid, &(le, re)) in chains_ends.iter().enumerate() {
            for (side, oe) in [(0usize, le), (1usize, re)] {
                let mut lst = Vec::new();
                for &b in &self.adj[oe as usize] {
                    let m = end_map[b as usize];
                    if m != u32::MAX {
                        lst.push(m);
                    }
                }
                new_adj[2 * nid + side] = lst;
            }
        }
        // compose unitig locations
        for t in 0..self.uloc.len() {
            let (nd, off, flip) = self.uloc[t];
            if nd == u32::MAX {
                continue;
            }
            let (nn, noff, nflip) = new_of_old[nd as usize];
            if nn == u32::MAX {
                self.uloc[t] = (u32::MAX, 0, false);
                continue;
            }
            let nko = self.nodes[nd as usize].nk;
            let nku = self.unk[t];
            let q0 = if !flip { off } else { off + nku - 1 };
            let q1 = if !flip { off + nku - 1 } else { off };
            let m = |q: u32| if !nflip { noff + q } else { noff + (nko - 1 - q) };
            let (a, b) = (m(q0), m(q1));
            self.uloc[t] = (nn, a.min(b), flip ^ nflip);
        }
        self.nodes = new_nodes;
        self.adj = new_adj;
    }

    fn is_dead_end(&self, e: usize) -> bool {
        self.adj[e].is_empty()
    }

    /// remove short dead-end branches hanging off a junction
    pub fn remove_tips(&mut self, max_len: usize) -> usize {
        let n = self.nodes.len();
        let ultra_max_len = max_len.saturating_mul(2);
        let mut del = Vec::new();
        for u in 0..n {
            if !self.nodes[u].alive {
                continue;
            }
            let ulen = self.nodes[u].len();
            if ulen > ultra_max_len {
                continue;
            }
            let d0 = self.adj[2 * u].len();
            let d1 = self.adj[2 * u + 1].len();
            if (d0 == 0) == (d1 == 0) {
                continue;
            }
            let a = if d0 == 0 { 2 * u + 1 } else { 2 * u };
            let cu = self.nodes[u].cov();
            if ulen <= max_len {
                // the junction it hangs from must have an alternative of at least the tip's coverage
                let mut alt = false;
                for &b in &self.adj[a] {
                    for &x in &self.adj[b as usize] {
                        let w = x as usize >> 1;
                        if w != u && self.nodes[w].alive && (self.nodes[w].cov() >= cu * 0.5 || self.nodes[w].len() > max_len) {
                            alt = true;
                        }
                    }
                }
                if alt {
                    del.push(u);
                }
            } else {
                // Relative-depth error tip (2k < len <= 4k, cov < 4% of >=25x parent junction)
                let mut alt_hi = false;
                for &b in &self.adj[a] {
                    for &x in &self.adj[b as usize] {
                        let w = x as usize >> 1;
                        if w != u && self.nodes[w].alive && self.nodes[w].cov() >= cu * 25.0 && self.nodes[w].cov() >= 25.0 {
                            alt_hi = true;
                        }
                    }
                }
                if alt_hi {
                    del.push(u);
                }
            }
        }
        for &u in &del {
            self.delete(u);
        }
        del.len()
    }

    /// pop simple bubbles: two parallel nodes between the same two ends; drop the weaker if its coverage
    /// is below ratio x the stronger
    pub fn pop_bubbles(&mut self, max_len: usize, ratio: f64) -> usize {
        let n = self.nodes.len();
        let mut del = vec![false; n];
        let mut cnt = 0;
        for a in 0..2 * n {
            if !self.nodes[a >> 1].alive || del[a >> 1] || self.adj[a].len() < 2 {
                continue;
            }
            let nb: Vec<u32> = self.adj[a].clone();
            for i in 0..nb.len() {
                for j in i + 1..nb.len() {
                    let (b1, b2) = (nb[i] as usize, nb[j] as usize);
                    let (v1, v2) = (b1 >> 1, b2 >> 1);
                    if v1 == v2 || del[v1] || del[v2] || v1 == a >> 1 || v2 == a >> 1 {
                        continue;
                    }
                    if self.nodes[v1].len() > max_len || self.nodes[v2].len() > max_len {
                        continue;
                    }
                    let (f1, f2) = (b1 ^ 1, b2 ^ 1);
                    if self.adj[b1].len() != 1 || self.adj[b2].len() != 1 {
                        continue;
                    }
                    if self.adj[f1].len() != 1 || self.adj[f2].len() != 1 || self.adj[f1][0] != self.adj[f2][0] {
                        continue;
                    }
                    let (l1, l2) = (self.nodes[v1].len() as i64, self.nodes[v2].len() as i64);
                    if (l1 - l2).abs() > 10.max(l1.max(l2) / 20) {
                        continue;
                    }
                    let (c1, c2) = (self.nodes[v1].cov(), self.nodes[v2].cov());
                    let (weak, ws, ss) = if c1 < c2 { (v1, c1, c2) } else { (v2, c2, c1) };
                    if ws < ratio * ss {
                        del[weak] = true;
                        cnt += 1;
                    }
                }
            }
        }
        for u in 0..n {
            if del[u] {
                self.delete(u);
            }
        }
        cnt
    }

    /// delete short nodes whose coverage is far below their strongest neighbour on both sides
    pub fn remove_low_local(&mut self, max_len: usize, ratio: f64) -> usize {
        let n = self.nodes.len();
        let ultra_max_len = (max_len * 3) / 2;
        let mut del = Vec::new();
        for u in 0..n {
            if !self.nodes[u].alive {
                continue;
            }
            let ulen = self.nodes[u].len();
            if ulen > ultra_max_len {
                continue;
            }
            let cu = self.nodes[u].cov();
            let eff_ratio = if ulen <= max_len {
                ratio
            } else {
                ratio.min(0.02)
            };
            let mut ok = true;
            let mut any = false;
            for side in 0..2 {
                let mut best = 0f64;
                for &b in &self.adj[2 * u + side] {
                    let w = b as usize >> 1;
                    if w != u {
                        best = best.max(self.nodes[w].cov());
                    }
                }
                if best == 0.0 {
                    ok = false;
                } else {
                    any = true;
                    if cu >= eff_ratio * best {
                        ok = false;
                    }
                }
            }
            if ok && any {
                del.push(u);
            }
        }
        for &u in &del {
            self.delete(u);
        }
        del.len()
    }

    /// Sever ultra-low-ratio (< 4%) error-halo links from short nodes (len <= max_len) attached to
    /// abundant (>= 25x) junctions that already have a >= 10x stronger continuing sibling branch.
    /// Never deletes nodes directly (preserves real low-depth genomes touching a high-depth repeat),
    /// while cleanly turning 2-node high-depth sequencing-error chains into trimmable dead-end tips.
    pub fn unlink_low_ratio_halos(&mut self, max_len: usize, ratio: f64) -> usize {
        if ratio <= 0.0 {
            return 0;
        }
        let n = self.nodes.len();
        let eff_ratio = ratio.min(0.04);
        let mut to_unlink: Vec<(usize, usize)> = Vec::new();
        for u in 0..n {
            if !self.nodes[u].alive || self.nodes[u].len() > max_len {
                continue;
            }
            let cu = self.nodes[u].cov();
            let mut queued_u = false;
            for side in 0..2 {
                if queued_u {
                    break;
                }
                let eu = 2 * u + side;
                // Only unlink when u has a continuing other side so it becomes a trimmable dead-end tip
                // (never a detached (0,0) floating crumb); 2-sided bridges are handled by remove_low_local.
                if self.adj[eu ^ 1].is_empty() {
                    continue;
                }
                for &ep_u32 in &self.adj[eu] {
                    let ep = ep_u32 as usize;
                    let p = ep >> 1;
                    if p == u || !self.nodes[p].alive {
                        continue;
                    }
                    let cp = self.nodes[p].cov();
                    if cp < 25.0 || cu >= eff_ratio * cp {
                        continue;
                    }
                    let mut has_strong_sib = false;
                    for &ew_u32 in &self.adj[ep] {
                        let w = (ew_u32 as usize) >> 1;
                        if w != u && w != p && self.nodes[w].alive && self.nodes[w].cov() >= cu * 10.0 && self.nodes[w].cov() >= 15.0 {
                            has_strong_sib = true;
                            break;
                        }
                    }
                    if has_strong_sib {
                        to_unlink.push((eu, ep));
                        queued_u = true;
                        break;
                    }
                }
            }
        }
        let mut cnt = 0usize;
        for (eu, ep) in to_unlink {
            if self.adj[ep].len() >= 2 && self.adj[eu].contains(&(ep as u32)) {
                self.unlink(eu, ep);
                cnt += 1;
            }
        }
        cnt
    }

    /// Sequence-identity guard for sympatric microdiversity SNP/indel bubbles:
    /// strips shared flanking prefix/suffix for fast banded Levenshtein and bounds edit distance
    /// against the true allele span `max(len_a, len_b) - (k - 1)` (not the stripped middle!),
    /// so clustered 3-5 SNP bubbles pass while divergent paralogs/repeats are rejected.
    fn bubble_arms_microdiv(a: &[u8], b: &[u8], k: usize, max_div_pct: usize) -> bool {
        let min_l = a.len().min(b.len());
        let mut lcp = 0usize;
        while lcp < min_l && a[lcp] == b[lcp] {
            lcp += 1;
        }
        let mut lcs = 0usize;
        let max_lcs = min_l - lcp;
        while lcs < max_lcs && a[a.len() - 1 - lcs] == b[b.len() - 1 - lcs] {
            lcs += 1;
        }
        let m1 = &a[lcp..a.len() - lcs];
        let m2 = &b[lcp..b.len() - lcs];
        let mid_max = m1.len().max(m2.len());
        if mid_max == 0 {
            return true;
        }
        let allele_len = a.len().max(b.len()).saturating_sub(k.saturating_sub(1)).max(1);
        let max_ed = (allele_len * max_div_pct / 100).max(1).min(mid_max);
        if mid_max >= 8 && max_ed * 2 >= mid_max && m1.len() == m2.len() {
            // Still reject completely unrelated 100%-divergent short inserts when mid_max >= 8
            let mm = m1.iter().zip(m2.iter()).filter(|(x, y)| x != y).count();
            if mm * 100 > mid_max * 50 && mm > 4 {
                return false;
            }
        }
        if m1.len().abs_diff(m2.len()) > max_ed {
            return false;
        }
        if m1.len() == m2.len() {
            let mm = m1.iter().zip(m2.iter()).filter(|(x, y)| x != y).count();
            if mm <= max_ed {
                return true;
            }
        }
        // Banded Levenshtein distance over the trimmed divergent interior
        let n1 = m1.len();
        let n2 = m2.len();
        let inf = max_ed + 1;
        let mut prev: Vec<usize> = (0..=n2).map(|j| if j <= max_ed { j } else { inf }).collect();
        let mut curr = vec![inf; n2 + 1];
        for i in 1..=n1 {
            let j_lo = i.saturating_sub(max_ed).max(1);
            let j_hi = (i + max_ed).min(n2);
            curr[0] = if i <= max_ed { i } else { inf };
            if j_lo > 1 {
                curr[j_lo - 1] = inf;
            }
            let mut row_min = curr[0];
            for j in j_lo..=j_hi {
                let cost = usize::from(m1[i - 1] != m2[j - 1]);
                let sub = prev[j - 1].saturating_add(cost);
                let del_c = prev[j].saturating_add(1);
                let ins_c = curr[j - 1].saturating_add(1);
                let v = sub.min(del_c).min(ins_c);
                curr[j] = v;
                if v < row_min {
                    row_min = v;
                }
            }
            if j_hi < n2 {
                curr[j_hi + 1] = inf;
            }
            if row_min > max_ed {
                return false;
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[n2] <= max_ed
    }

    /// Opt-in sympatric microdiversity bubble popper (--pop-microdiv-bubbles):
    /// pops simple 2-arm reconverging bubbles (including equal-coverage ties, deterministically)
    /// when interior sequence divergence is <= 12% (or <= 3 edits), transferring popped-arm
    /// coverage to the surviving allele to conserve local flow.
    pub fn pop_microdiv_bubbles(&mut self, max_len: usize) -> usize {
        let n = self.nodes.len();
        let mut del = vec![false; n];
        let mut add_sum = vec![0.0f64; n];
        let mut cnt = 0usize;
        for a in 0..2 * n {
            if !self.nodes[a >> 1].alive || del[a >> 1] || self.adj[a].len() < 2 {
                continue;
            }
            let nb: Vec<u32> = self.adj[a].clone();
            for i in 0..nb.len() {
                for j in i + 1..nb.len() {
                    let (b1, b2) = (nb[i] as usize, nb[j] as usize);
                    let (v1, v2) = (b1 >> 1, b2 >> 1);
                    if v1 == v2 || del[v1] || del[v2] || v1 == a >> 1 || v2 == a >> 1 {
                        continue;
                    }
                    if self.nodes[v1].len() > max_len || self.nodes[v2].len() > max_len {
                        continue;
                    }
                    let (f1, f2) = (b1 ^ 1, b2 ^ 1);
                    if self.adj[b1].len() != 1 || self.adj[b2].len() != 1 {
                        continue;
                    }
                    if self.adj[f1].len() != 1 || self.adj[f2].len() != 1 || self.adj[f1][0] != self.adj[f2][0] {
                        continue;
                    }
                    let (l1, l2) = (self.nodes[v1].len() as i64, self.nodes[v2].len() as i64);
                    if (l1 - l2).abs() > 10.max(l1.max(l2) / 20) {
                        continue;
                    }
                    let s1 = self.oseq(v1, (b1 & 1) == 1);
                    let s2 = self.oseq(v2, (b2 & 1) == 1);
                    if !Self::bubble_arms_microdiv(&s1, &s2, self.k, 2) {
                        continue;
                    }
                    let (c1, c2) = (self.nodes[v1].cov(), self.nodes[v2].cov());
                    let (strong, weak) = if (c1 - c2).abs() > 1e-6 {
                        if c1 > c2 { (v1, v2) } else { (v2, v1) }
                    } else if self.nodes[v1].len() != self.nodes[v2].len() {
                        if self.nodes[v1].len() > self.nodes[v2].len() { (v1, v2) } else { (v2, v1) }
                    } else if self.nodes[v1].seq <= self.nodes[v2].seq {
                        (v1, v2)
                    } else {
                        (v2, v1)
                    };
                    add_sum[strong] += self.nodes[weak].cov() * self.nodes[strong].nk as f64;
                    del[weak] = true;
                    cnt += 1;
                }
            }
        }
        for u in 0..n {
            if !del[u] && add_sum[u] > 0.0 {
                self.nodes[u].sum += add_sum[u];
            }
        }
        for u in 0..n {
            if del[u] {
                self.delete(u);
            }
        }
        cnt
    }

    /// Bounded strictly-closed superbubble popper for compound sympatric microdiversity
    /// (2..=max_nodes interior nodes, e.g., 2-hop/3-hop serial or recombinant SNP diamonds
    /// when SNP density ~1% exceeds 1/k). Strictly requires:
    ///   - Zero external edges entering or leaving interior `S` (closed Kahn superbubble `(a, z)`).
    ///   - Acyclic DAG with <= 16 paths and all path sequences <= `max_len`.
    ///   - EVERY non-best path matches `best_path` within 5% length and <= `max_div_pct`% edit divergence
    ///     (guarantees paralogs & divergent repeats are NEVER collapsed).
    pub fn pop_microdiv_superbubbles(&mut self, max_nodes: usize, max_len: usize, max_div_pct: usize) -> usize {
        let n = self.nodes.len();
        let k1 = self.k.saturating_sub(1);
        let mut touched = vec![false; n];
        let mut del = vec![false; n];
        let mut add_sum = vec![0.0f64; n];
        let mut cnt = 0usize;

        for a in 0..2 * n {
            let ua = a >> 1;
            if !self.nodes[ua].alive || touched[ua] {
                continue;
            }
            let deg_a = self.adj[a].len();
            if deg_a < 2 || deg_a > 4 {
                continue;
            }
            let mut s_nodes: Vec<usize> = Vec::with_capacity(max_nodes);
            let mut in_s: Vec<(usize, u32)> = Vec::with_capacity(max_nodes);
            let mut allowed_sources: Vec<u32> = Vec::with_capacity(max_nodes + 1);
            allowed_sources.push(a as u32);
            let mut frontier: Vec<u32> = Vec::with_capacity(8);
            let mut ok_init = true;
            for &e in &self.adj[a] {
                let u = (e >> 1) as usize;
                if u == ua || !self.nodes[u].alive {
                    ok_init = false;
                    break;
                }
                if !frontier.contains(&e) {
                    frontier.push(e);
                }
            }
            if !ok_init || frontier.len() < 2 {
                continue;
            }

            let mut sink: Option<u32> = None;
            loop {
                if frontier.len() == 1 && s_nodes.len() >= 2 {
                    let z = frontier[0];
                    let uz = (z >> 1) as usize;
                    if uz != ua
                        && !touched[uz]
                        && self.nodes[uz].alive
                        && !in_s.iter().any(|&(su, _)| su == uz)
                    {
                        sink = Some(z);
                    }
                    break;
                }
                if s_nodes.len() >= max_nodes || frontier.is_empty() {
                    break;
                }
                // Pick deterministic smallest ready end in frontier
                let mut pick_idx: Option<usize> = None;
                let mut pick_e: u32 = u32::MAX;
                for (fi, &e) in frontier.iter().enumerate() {
                    let u = (e >> 1) as usize;
                    if u == ua || touched[u] || !self.nodes[u].alive || self.nodes[u].len() > max_len {
                        continue;
                    }
                    if in_s.iter().any(|&(su, _)| su == u) {
                        continue;
                    }
                    let out_e = (e ^ 1) as usize;
                    if self.adj[out_e].is_empty() || self.adj[out_e].len() > 4 {
                        continue;
                    }
                    if self.adj[e as usize].iter().all(|src| allowed_sources.contains(src)) {
                        if e < pick_e {
                            pick_e = e;
                            pick_idx = Some(fi);
                        }
                    }
                }
                let Some(fi) = pick_idx else { break };
                let e = frontier.swap_remove(fi);
                let u = (e >> 1) as usize;
                s_nodes.push(u);
                in_s.push((u, e));
                let out_e = e ^ 1;
                allowed_sources.push(out_e);
                let mut cyc = false;
                for &nxt in &self.adj[out_e as usize] {
                    let nu = (nxt >> 1) as usize;
                    if nxt == a as u32 || nu == ua || in_s.iter().any(|&(su, _)| su == nu) {
                        cyc = true;
                        break;
                    }
                    if !frontier.contains(&nxt) {
                        frontier.push(nxt);
                    }
                }
                if cyc {
                    break;
                }
            }
            let Some(z) = sink else { continue };
            let uz = (z >> 1) as usize;
            // Disallow direct shortcut edge a -> z (could be a tandem repeat loop)
            if self.adj[a].contains(&z) {
                continue;
            }

            // Enumerate all simple paths from `a` to `z` strictly inside `in_s`
            const MAX_PATHS: usize = 16;
            let mut paths: Vec<(Vec<usize>, Vec<u8>, f64)> = Vec::new();
            let mut stack: Vec<(Vec<(usize, u32)>, usize)> = Vec::new();
            let mut init_edges: Vec<u32> = self.adj[a].clone();
            init_edges.sort_unstable();
            let mut too_complex = false;
            for e in init_edges {
                let u = (e >> 1) as usize;
                if in_s.iter().any(|&(su, se)| su == u && se == e) {
                    stack.push((vec![(u, e)], self.nodes[u].len()));
                } else {
                    too_complex = true;
                    break;
                }
            }
            while let Some((path, cur_len)) = stack.pop() {
                if too_complex {
                    break;
                }
                let &(_, last_e) = path.last().unwrap();
                let out_e = (last_e ^ 1) as usize;
                let mut nbs: Vec<u32> = self.adj[out_e].clone();
                nbs.sort_unstable();
                for nxt in nbs {
                    if nxt == z {
                        if paths.len() >= MAX_PATHS {
                            too_complex = true;
                            break;
                        }
                        let mut seq = Vec::with_capacity(cur_len);
                        let (mut sum, mut nk) = (0.0f64, 0u32);
                        let mut uids = Vec::with_capacity(path.len());
                        for (pi, &(pu, pe)) in path.iter().enumerate() {
                            let s = self.oseq(pu, (pe & 1) == 1);
                            if pi == 0 {
                                seq.extend_from_slice(&s);
                            } else if s.len() > k1 {
                                seq.extend_from_slice(&s[k1..]);
                            }
                            sum += self.nodes[pu].sum;
                            nk += self.nodes[pu].nk;
                            uids.push(pu);
                        }
                        paths.push((uids, seq, sum / nk.max(1) as f64));
                    } else {
                        let nu = (nxt >> 1) as usize;
                        if !in_s.iter().any(|&(su, se)| su == nu && se == nxt) || path.iter().any(|&(pu, _)| pu == nu) {
                            too_complex = true;
                            break;
                        }
                        let nlen = cur_len + self.nodes[nu].len().saturating_sub(k1);
                        if nlen > max_len || path.len() >= max_nodes {
                            too_complex = true;
                            break;
                        }
                        let mut np = path.clone();
                        np.push((nu, nxt));
                        stack.push((np, nlen));
                    }
                }
            }
            if too_complex || paths.len() < 2 {
                continue;
            }

            // Pick deterministic heaviest path
            let mut best_i = 0usize;
            for i in 1..paths.len() {
                let (c1, c2) = (paths[i].2, paths[best_i].2);
                let better = if (c1 - c2).abs() > 1e-6 {
                    c1 > c2
                } else if paths[i].1.len() != paths[best_i].1.len() {
                    paths[i].1.len() > paths[best_i].1.len()
                } else {
                    paths[i].1 < paths[best_i].1
                };
                if better {
                    best_i = i;
                }
            }

            // Paralog guard: EVERY alternative path must match best path in length (<=5% / <=10bp) and edit divergence
            let best_seq = &paths[best_i].1;
            let bl = best_seq.len() as i64;
            let mut all_microdiv = true;
            for (i, (_, pseq, _)) in paths.iter().enumerate() {
                if i == best_i {
                    continue;
                }
                let pl = pseq.len() as i64;
                if (pl - bl).abs() > 10.max(bl.max(pl) / 20) || !Self::bubble_arms_microdiv(best_seq, pseq, self.k, max_div_pct) {
                    all_microdiv = false;
                    break;
                }
            }
            if !all_microdiv {
                continue;
            }

            let best_nodes = &paths[best_i].0;
            let mut del_sum = 0.0f64;
            let mut n_del_here = 0usize;
            for &u in &s_nodes {
                if !best_nodes.contains(&u) {
                    del[u] = true;
                    del_sum += self.nodes[u].sum;
                    n_del_here += 1;
                }
            }
            if n_del_here > 0 {
                let best_nk: f64 = best_nodes.iter().map(|&u| self.nodes[u].nk as f64).sum::<f64>().max(1.0);
                for &u in best_nodes {
                    add_sum[u] += del_sum * (self.nodes[u].nk as f64 / best_nk);
                }
                touched[ua] = true;
                touched[uz] = true;
                for &u in &s_nodes {
                    touched[u] = true;
                }
                cnt += n_del_here;
            }
        }

        for u in 0..n {
            if !del[u] && add_sum[u] > 0.0 {
                self.nodes[u].sum += add_sum[u];
            }
        }
        for u in 0..n {
            if del[u] {
                self.delete(u);
            }
        }
        cnt
    }

    /// Bounded local pairwise microdiversity path unzipper (MEGAHIT `MergeSimilarPath`-style):
    /// From each fork `a`, searches up to `max_len` bp / 64 states across distinct starting branches
    /// to find the nearest reconverging homologous pair `(P1, P2)` meeting at some end `z` with
    /// <= 5% length diff and <= `max_div_pct`% allele divergence. Unlinks ONLY `(a, b_weak)` on the
    /// weaker arm while strictly preserving `b_strong` (cannot disconnect any genome path!).
    /// Unzips arbitrarily long braided SNP chains (`>1%` SNP density) directly in `unitig_graph.gfa`.
    pub fn pop_microdiv_paths(&mut self, max_len: usize, max_div_pct: usize) -> usize {
        let n = self.nodes.len();
        let k1 = self.k.saturating_sub(1);
        let mut to_unlink: Vec<(usize, u32, u32)> = Vec::new(); // (fork_end a, weak_nb, strong_nb)

        #[derive(Clone, Copy)]
        struct PSt {
            end: u32,
            branch: u8,
            dist: usize,
            parent: u16,
            expanded: bool,
        }

        let mut states: Vec<PSt> = Vec::with_capacity(64);
        let mut seen: Vec<(u32, u8, u16)> = Vec::with_capacity(64);

        for a in 0..2 * n {
            let ua = a >> 1;
            if !self.nodes[ua].alive {
                continue;
            }
            let deg_a = self.adj[a].len();
            if deg_a < 2 || deg_a > 4 {
                continue;
            }
            let mut init_ends: Vec<u32> = self.adj[a].clone();
            init_ends.sort_unstable();
            states.clear();
            seen.clear();
            for (bi, &e) in init_ends.iter().enumerate() {
                let u = (e >> 1) as usize;
                if u == ua || !self.nodes[u].alive {
                    continue;
                }
                let d = self.nodes[u].len();
                if d > max_len {
                    continue;
                }
                let si = states.len() as u16;
                states.push(PSt { end: e, branch: bi as u8, dist: d, parent: u16::MAX, expanded: false });
                seen.push((e, bi as u8, si));
            }
            if states.len() < 2 {
                continue;
            }

            let mut found_pair: Option<(u16, u16)> = None;
            loop {
                // Pop unexpanded state with smallest cumulative dist (deterministic tie-break by index)
                let mut best_si: Option<usize> = None;
                let mut best_d = usize::MAX;
                for (si, st) in states.iter().enumerate() {
                    if !st.expanded && st.dist < best_d {
                        best_d = st.dist;
                        best_si = Some(si);
                    }
                }
                let Some(si) = best_si else { break };
                states[si].expanded = true;
                let st = states[si];
                let out_e = (st.end ^ 1) as usize;
                if self.adj[out_e].is_empty() || self.adj[out_e].len() > 4 {
                    continue;
                }
                let mut nbs: Vec<u32> = self.adj[out_e].clone();
                nbs.sort_unstable();
                for nxt in nbs {
                    let nu = (nxt >> 1) as usize;
                    if nu == ua || !self.nodes[nu].alive {
                        continue;
                    }
                    // Check if `nxt` was already reached by a DIFFERENT initial branch!
                    let mut hit_other: Option<u16> = None;
                    let mut hit_same = false;
                    for &(se, sb, sidx) in &seen {
                        if se == nxt {
                            if sb == st.branch {
                                hit_same = true;
                            } else if hit_other.is_none() {
                                hit_other = Some(sidx);
                            }
                        }
                    }
                    if let Some(other_si) = hit_other {
                        // Candidate reconvergence at `nxt`: enforce canonical direction `a < nxt` so
                        // we unlink only ONE end of the weak arm (keeping it attached at `nxt` for clean
                        // deletion by `remove_microdiv_tips` rather than leaving a detached floating island!).
                        let p1_end = states[other_si as usize].parent;
                        if p1_end != u16::MAX && (a as u32) < nxt {
                            found_pair = Some((p1_end, si as u16));
                            break;
                        }
                    }
                    if !hit_same && states.len() < 64 {
                        let nd = st.dist + self.nodes[nu].len().saturating_sub(k1);
                        if nd <= max_len {
                            let nsi = states.len() as u16;
                            states.push(PSt {
                                end: nxt,
                                branch: st.branch,
                                dist: nd,
                                parent: si as u16,
                                expanded: false,
                            });
                            seen.push((nxt, st.branch, nsi));
                        }
                    }
                }
                if found_pair.is_some() {
                    break;
                }
            }

            let Some((s1_end, s2_end)) = found_pair else { continue };
            // Trace both paths back to `a`
            let trace = |mut cur: u16| -> Vec<u32> {
                let mut v = Vec::new();
                while cur != u16::MAX {
                    v.push(states[cur as usize].end);
                    cur = states[cur as usize].parent;
                }
                v.reverse();
                v
            };
            let p1 = trace(s1_end);
            let p2 = trace(s2_end);
            if p1.is_empty() || p2.is_empty() || p1[0] == p2[0] {
                continue;
            }
            // Paths must be node-disjoint on their interior
            let mut disjoint = true;
            for &e1 in &p1 {
                let u1 = e1 >> 1;
                if p2.iter().any(|&e2| (e2 >> 1) == u1) {
                    disjoint = false;
                    break;
                }
            }
            if !disjoint {
                continue;
            }
            let spell = |p: &[u32]| -> (Vec<u8>, f64) {
                let mut seq = Vec::new();
                let (mut sum, mut nk) = (0.0f64, 0u32);
                for (i, &e) in p.iter().enumerate() {
                    let u = (e >> 1) as usize;
                    let s = self.oseq(u, (e & 1) == 1);
                    if i == 0 {
                        seq.extend_from_slice(&s);
                    } else if s.len() > k1 {
                        seq.extend_from_slice(&s[k1..]);
                    }
                    sum += self.nodes[u].sum;
                    nk += self.nodes[u].nk;
                }
                (seq, sum / nk.max(1) as f64)
            };
            let (seq1, cov1) = spell(&p1);
            let (seq2, cov2) = spell(&p2);
            let (l1, l2) = (seq1.len() as i64, seq2.len() as i64);
            if (l1 - l2).abs() > 10.max(l1.max(l2) / 20) {
                continue;
            }
            if !Self::bubble_arms_microdiv(&seq1, &seq2, self.k, max_div_pct) {
                continue;
            }
            let p1_stronger = if (cov1 - cov2).abs() > 1e-6 {
                cov1 > cov2
            } else if seq1.len() != seq2.len() {
                seq1.len() > seq2.len()
            } else {
                seq1 <= seq2
            };
            let (b_strong, b_weak) = if p1_stronger { (p1[0], p2[0]) } else { (p2[0], p1[0]) };
            to_unlink.push((a, b_weak, b_strong));
        }

        let mut cnt = 0usize;
        for (a, b_weak, b_strong) in to_unlink {
            if self.adj[a].len() >= 2 && self.adj[a].contains(&b_strong) && self.adj[a].contains(&b_weak) {
                self.unlink(a, b_weak as usize);
                cnt += 1;
            }
        }
        cnt
    }

    /// Remove dead-end broken-bubble microdiversity tips (`len <= max_len`, e.g. `5 * k`) whose sequence
    /// shares >= `100 - max_div_pct`% prefix identity with a stronger/continuing sibling branch at the
    /// same fork (heals broken minor-allele tips that exceed `2 * k` without touching real branches).
    pub fn remove_microdiv_tips(&mut self, max_len: usize, max_div_pct: usize) -> usize {
        let n = self.nodes.len();
        let mut del = vec![false; n];
        let mut cnt = 0usize;
        for u in 0..n {
            if !self.nodes[u].alive || del[u] || self.nodes[u].len() > max_len {
                continue;
            }
            let d0 = self.adj[2 * u].len();
            let d1 = self.adj[2 * u + 1].len();
            if (d0 == 0) == (d1 == 0) {
                continue;
            }
            let eu = if d0 == 0 { 2 * u + 1 } else { 2 * u };
            if self.adj[eu].len() != 1 {
                continue;
            }
            let fork = self.adj[eu][0] as usize;
            if !self.nodes[fork >> 1].alive || del[fork >> 1] || self.adj[fork].len() < 2 {
                continue;
            }
            let cu = self.nodes[u].cov();
            let lu = self.nodes[u].len();
            // Sequence of tip u leaving the fork (entering u at eu)
            let su = self.oseq(u, (eu & 1) == 1);
            let mut is_hom_tip = false;
            for &ew_u32 in &self.adj[fork] {
                let ew = ew_u32 as usize;
                let w = ew >> 1;
                if w == u || w == (fork >> 1) || !self.nodes[w].alive || del[w] {
                    continue;
                }
                let cw = self.nodes[w].cov();
                let lw = self.nodes[w].len();
                let w_continues = !self.adj[ew ^ 1].is_empty();
                let w_stronger = if w_continues {
                    cw >= cu * 0.8 || lw > lu
                } else if lw != lu {
                    lw > lu && cw >= cu * 0.8
                } else if (cw - cu).abs() > 1e-6 {
                    cw > cu
                } else {
                    self.nodes[w].seq < self.nodes[u].seq
                };
                if !w_stronger {
                    continue;
                }
                let sw = self.oseq(w, (ew & 1) == 1);
                let cmp_l = su.len().min(sw.len());
                if cmp_l > self.k && Self::bubble_arms_microdiv(&su[..cmp_l], &sw[..cmp_l], self.k, max_div_pct) {
                    is_hom_tip = true;
                    break;
                }
            }
            if is_hom_tip {
                del[u] = true;
                cnt += 1;
            }
        }
        for u in 0..n {
            if del[u] {
                self.delete(u);
            }
        }
        cnt
    }

    pub fn clean(&mut self, rounds: usize, bubble_ratio: f64, low_ratio: f64) {
        self.clean_ex(rounds, bubble_ratio, low_ratio, false);
    }

    /// Lossless-mode minimal 1-cov sequencing-error dead-end tip trimmer.
    /// Deletes ONLY single-read dead-end stubs (`len <= max_len` and `cov <= 1.5`) hanging off a junction
    /// with a strongly supported alternative (`cov >= 3.0 * tip_cov` or `len > max_len`).
    /// Preserves 100% of allelic bubbles, low-coverage real branches, and multi-copy repeats.
    pub fn remove_err_tips_1cov(&mut self, max_len: usize) -> usize {
        let n = self.nodes.len();
        let mut del = Vec::new();
        for u in 0..n {
            if !self.nodes[u].alive || self.nodes[u].len() > max_len || self.nodes[u].cov() > 1.5 {
                continue;
            }
            let d0 = self.adj[2 * u].len();
            let d1 = self.adj[2 * u + 1].len();
            if (d0 == 0) == (d1 == 0) {
                continue;
            }
            let a = if d0 == 0 { 2 * u + 1 } else { 2 * u };
            let cu = self.nodes[u].cov();
            let mut alt = false;
            for &b in &self.adj[a] {
                for &x in &self.adj[b as usize] {
                    let w = x as usize >> 1;
                    if w != u && self.nodes[w].alive && (self.nodes[w].cov() >= cu * 3.0 || self.nodes[w].len() > max_len) {
                        alt = true;
                    }
                }
            }
            if alt {
                del.push(u);
            }
        }
        for &u in &del {
            self.delete(u);
        }
        del.len()
    }

    /// True lossless-unitig graph cleanup (`--lossless-unitigs`):
    /// ZERO bubble popping, ZERO low-local branch cuts — trims ONLY `<=1.5x` 1-cov sequencing-error
    /// dead-end stubs and collapses strictly unbranched `in=1, out=1` unitig chains.
    pub fn clean_lossless(&mut self) {
        let k = self.k;
        for r in 0..2 {
            let t = self.remove_err_tips_1cov(2 * k);
            if t > 0 {
                self.compact();
            }
            eprintln!("[clean-lossless k={} r{}] err_tips_1cov={} -> {} nodes", k, r, t, self.nodes.len());
            if t == 0 {
                break;
            }
        }
    }

    pub fn clean_ex(&mut self, rounds: usize, bubble_ratio: f64, low_ratio: f64, microdiv_bubbles: bool) {
        let k = self.k;
        let do_md = microdiv_bubbles && k >= 49;
        for r in 0..rounds {
            let mut t = self.remove_tips(2 * k);
            let mut b = self.pop_bubbles(3 * k, bubble_ratio);
            if do_md {
                b += self.pop_microdiv_bubbles(3 * k);
                if b > 0 {
                    self.compact();
                }
                b += self.pop_microdiv_superbubbles(24, 8 * k, 2);
            }
            let mut l = self.remove_low_local(2 * k, low_ratio);
            let h = self.unlink_low_ratio_halos(2 * k, low_ratio);
            if h > 0 {
                t += self.remove_tips(2 * k);
            }
            l += h;
            if t + b + l > 0 {
                self.compact();
            }
            eprintln!("[clean k={} r{}] tips {} bubbles {} lowlocal {} -> {} nodes", k, r, t, b, l, self.nodes.len());
            let keep_bub = do_md && (t + b) * 500 >= self.nodes.len().max(1);
            if t + b + l == 0 || (!keep_bub && r >= 1 && (t + b + l) * 200 < self.nodes.len().max(1)) {
                break;
            }
        }
    }

    /// Generalized dead-end mercy/overlap stitcher (minimizer-indexed globally unique + opposing-overlap
    /// anchors + 0-mismatch full read verification + smooth Poisson/Phred LLR + closed-loop 2-read bridging).
    pub fn stitch_dead_ends(&mut self, reads: &Reads, threads: usize) -> usize {
        self.stitch_dead_ends_ex(reads, threads, 0.0, true)
    }

    pub fn stitch_dead_ends_ex(
        &mut self,
        reads: &Reads,
        threads: usize,
        llr_min: f64,
        enable_2read: bool,
    ) -> usize {
        self.stitch_dead_ends_with_spans(reads, threads, llr_min, enable_2read).0
    }

    pub fn stitch_dead_ends_with_spans(
        &mut self,
        reads: &Reads,
        threads: usize,
        llr_min: f64,
        enable_2read: bool,
    ) -> (usize, FxHashMap<u32, Vec<(u32, u32)>>) {
        const MAX_GAP: isize = 100;
        const MULTI_VAL: u64 = u64::MAX;

        #[inline(always)]
        fn mix_st(mut x: u64) -> u64 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        }

        // Single-pass 1/8 fractional-hash canonical ks-mer extractor: O(m) with zero inner window loop!
        #[inline]
        fn extract_st_mins(seq: &[u8], ks: usize, cks: &Kctx, out: &mut Vec<(u64, usize, u8)>) {
            out.clear();
            if seq.len() < ks {
                return;
            }
            let kmask = cks.masks[0];
            let top_bit = cks.top_bit;
            let mut fw: u64 = 0;
            let mut rv: u64 = 0;
            let mut v = 0usize;
            let mut best = (u64::MAX, 0u64, 0usize, 0u8);
            for (p, &b) in seq.iter().enumerate() {
                if b > 3 {
                    v = 0;
                    fw = 0;
                    rv = 0;
                    continue;
                }
                let bu = b as u64;
                fw = ((fw << 2) | bu) & kmask;
                rv = (rv >> 2) | ((3 - bu) << top_bit);
                v += 1;
                if v >= ks {
                    let (k, co) = if fw <= rv { (fw, 0u8) } else { (rv, 1u8) };
                    let h = mix_st(k);
                    if (h & 7) == 0 {
                        out.push((k, p + 1 - ks, co));
                    } else if out.is_empty() && h < best.0 {
                        best = (h, k, p + 1 - ks, co);
                    }
                }
            }
            if out.is_empty() && best.0 != u64::MAX {
                out.push((best.1, best.2, best.3));
            }
        }

        let n = self.nodes.len();
        if n < 2 {
            return (0, FxHashMap::default());
        }
        let k = self.k;
        let ks: usize = if k < 31 { 19 } else { 25 };
        let win: usize = 140usize.max(k + ks);
        let min_node_len = k.max(ks);
        let cks = Kctx::new(ks);

        // Identify dead ends (deg == 0)
        let mut is_dead = vec![false; 2 * n];
        let mut n_dead = 0usize;
        for u in 0..n {
            if !self.nodes[u].alive || self.nodes[u].seq.len() < min_node_len {
                continue;
            }
            if self.adj[2 * u].is_empty() {
                is_dead[2 * u] = true;
                n_dead += 1;
            }
            if self.adj[2 * u + 1].is_empty() {
                is_dead[2 * u + 1] = true;
                n_dead += 1;
            }
        }
        if n_dead < 2 {
            return (0, FxHashMap::default());
        }

        // Pass 1: collect ks-mer minimizers within `win` bp of dead ends.
        // Payload: (end << 17) | (dist_to_tip << 1) | orient_vs_exit
        let is_dead_ref = &is_dead;
        let nodes_ref = &self.nodes;
        let parts: Vec<Vec<(u64, u64)>> = par_fold(n, 2048, threads, Vec::new, |out, a, b| {
            let mut mins = Vec::new();
            let mut rcbuf = Vec::new();
            for u in a..b {
                let nd = &nodes_ref[u];
                if !nd.alive || nd.seq.len() < min_node_len {
                    continue;
                }
                let seq = &nd.seq;
                let slen = seq.len();
                if is_dead_ref[2 * u + 1] {
                    let end = (2 * u + 1) as u64;
                    let start = slen.saturating_sub(win);
                    let wsl = &seq[start..slen];
                    extract_st_mins(wsl, ks, &cks, &mut mins);
                    for &(key, kstart, co) in &mins {
                        let dist = (wsl.len() - (kstart + ks)) as u64;
                        let payload = (end << 17) | (dist << 1) | (co as u64);
                        out.push((key, payload));
                    }
                }
                if is_dead_ref[2 * u] {
                    let end = (2 * u) as u64;
                    let lim = slen.min(win);
                    rcbuf.clear();
                    for idx in (0..lim).rev() {
                        let bb = seq[idx];
                        rcbuf.push(if bb < 4 { 3 - bb } else { 4 });
                    }
                    extract_st_mins(&rcbuf, ks, &cks, &mut mins);
                    for &(key, kstart, co) in &mins {
                        let dist = (rcbuf.len() - (kstart + ks)) as u64;
                        let payload = (end << 17) | (dist << 1) | (co as u64);
                        out.push((key, payload));
                    }
                }
            }
        });

        let tot_k: usize = parts.iter().map(|v| v.len()).sum();
        if tot_k == 0 {
            return (0, FxHashMap::default());
        }
        let mut all_k: Vec<(u64, u64)> = Vec::with_capacity(tot_k);
        for p in parts {
            all_k.extend_from_slice(&p);
        }
        par_sort_by(&mut all_k, threads, &|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        // Keep BOTH globally unique dead-end minimizers (`j == i + 1`) AND opposing overlapping
        // dead-end minimizers (`j == i + 2`, different nodes, opposite exiting orientation -> fixes
        // blindness to read-spanned overlaps > read_len - 2*KS, e.g. 101..118 bp on 150 bp reads!).
        const NSH: usize = 64;
        let mut per_sh: Vec<Vec<(u64, u64)>> = (0..NSH).map(|_| Vec::new()).collect();
        let mut pair_per_sh: Vec<Vec<(u64, u64)>> = (0..NSH).map(|_| Vec::new()).collect();
        let mut pair_vals: Vec<(u64, u64)> = Vec::new();
        let mut i = 0usize;
        while i < all_k.len() {
            let key = all_k[i].0;
            let mut j = i + 1;
            while j < all_k.len() && all_k[j].0 == key {
                j += 1;
            }
            if j == i + 1 {
                let h = Km::<1>([key]).hash();
                let sh = ((h >> 58) as usize) & (NSH - 1);
                per_sh[sh].push((key, all_k[i].1));
            } else if j == i + 2 {
                let p0 = all_k[i].1;
                let p1 = all_k[i + 1].1;
                let e0 = (p0 >> 17) as u32;
                let e1 = (p1 >> 17) as u32;
                let eo0 = (p0 & 1) as u8;
                let eo1 = (p1 & 1) as u8;
                if (e0 >> 1) != (e1 >> 1) && eo0 != eo1 {
                    let h = Km::<1>([key]).hash();
                    let sh = ((h >> 58) as usize) & (NSH - 1);
                    let pidx = pair_vals.len() as u64;
                    pair_vals.push((p0, p1));
                    pair_per_sh[sh].push((key, pidx));
                }
            }
            i = j;
        }
        drop(all_k);

        let total_st_keys: usize = per_sh.iter().map(|v| v.len()).sum::<usize>()
            + pair_per_sh.iter().map(|v| v.len()).sum::<usize>();
        let bf_nblk: usize = (total_st_keys.saturating_mul(16) / 512).next_power_of_two().clamp(1024, 4_194_304);
        let use_bf = total_st_keys.saturating_mul(10) <= bf_nblk.saturating_mul(512);
        let bf_bmask = bf_nblk - 1;
        let bf_at: Vec<std::sync::atomic::AtomicU64> = if use_bf {
            (0..bf_nblk * 8).map(|_| std::sync::atomic::AtomicU64::new(0)).collect()
        } else {
            Vec::new()
        };
        let per_sh_m: Vec<std::sync::Mutex<Vec<(u64, u64)>>> = per_sh.into_iter().map(std::sync::Mutex::new).collect();
        let pair_sh_m: Vec<std::sync::Mutex<Vec<(u64, u64)>>> = pair_per_sh.into_iter().map(std::sync::Mutex::new).collect();
        let sh_maps_m: Vec<std::sync::Mutex<Option<FastU64Map>>> = (0..NSH).map(|_| std::sync::Mutex::new(None)).collect();
        let pair_maps_m: Vec<std::sync::Mutex<Option<FastU64Map>>> = (0..NSH).map(|_| std::sync::Mutex::new(None)).collect();
        par_fold(NSH, 1, threads, || (), |_, a, b| {
            use std::sync::atomic::Ordering::Relaxed;
            for sh in a..b {
                let items = std::mem::take(&mut *per_sh_m[sh].lock().unwrap());
                let mut m = FastU64Map::with_capacity(items.len().max(16));
                for (k25, val) in items {
                    if use_bf {
                        let h = Km::<1>([k25]).hash();
                        let blk = ((h as usize) & bf_bmask) << 3;
                        unsafe {
                            bf_at.get_unchecked(blk + (((h >> 23) as usize) & 7)).fetch_or(1u64 << ((h >> 26) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 32) as usize) & 7)).fetch_or(1u64 << ((h >> 35) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 41) as usize) & 7)).fetch_or(1u64 << ((h >> 44) & 63), Relaxed);
                        }
                    }
                    m.insert_unique(k25, val);
                }
                *sh_maps_m[sh].lock().unwrap() = Some(m);

                let pitems = std::mem::take(&mut *pair_sh_m[sh].lock().unwrap());
                let mut pm = FastU64Map::with_capacity(pitems.len().max(16));
                for (k25, val) in pitems {
                    if use_bf {
                        let h = Km::<1>([k25]).hash();
                        let blk = ((h as usize) & bf_bmask) << 3;
                        unsafe {
                            bf_at.get_unchecked(blk + (((h >> 23) as usize) & 7)).fetch_or(1u64 << ((h >> 26) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 32) as usize) & 7)).fetch_or(1u64 << ((h >> 35) & 63), Relaxed);
                            bf_at.get_unchecked(blk + (((h >> 41) as usize) & 7)).fetch_or(1u64 << ((h >> 44) & 63), Relaxed);
                        }
                    }
                    pm.insert_unique(k25, val);
                }
                *pair_maps_m[sh].lock().unwrap() = Some(pm);
            }
        });
        let bf: Vec<u64> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(bf_at);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut u64, v.len(), v.capacity())
        };
        let bf_ref = &bf;
        let sh_maps: Vec<FastU64Map> = sh_maps_m.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
        let pair_sh_maps: Vec<FastU64Map> = pair_maps_m.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();

        // Pass 2: invalidate any dead-end or opposing-overlap minimizer occurring in any non-dead interior!
        let dup_parts: Vec<Vec<u64>> = par_fold(n, 2048, threads, Vec::new, |out, a, b| {
            let mut mins = Vec::new();
            for u in a..b {
                let nd = &nodes_ref[u];
                if !nd.alive || nd.seq.len() < ks {
                    continue;
                }
                let seq = &nd.seq;
                let slen = seq.len();
                let left_dead = is_dead_ref[2 * u];
                let right_dead = is_dead_ref[2 * u + 1];
                extract_st_mins(seq, ks, &cks, &mut mins);
                for &(key, kstart, _) in &mins {
                    let pend = kstart + ks - 1;
                    let in_left = left_dead && pend < win;
                    let in_right = right_dead && kstart >= slen.saturating_sub(win);
                    if in_left || in_right {
                        continue;
                    }
                    let h = Km::<1>([key]).hash();
                    if use_bf {
                        let blk = ((h as usize) & bf_bmask) << 3;
                        if (unsafe { *bf_ref.get_unchecked(blk + (((h >> 23) as usize) & 7)) } & (1u64 << ((h >> 26) & 63))) == 0
                            || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 32) as usize) & 7)) } & (1u64 << ((h >> 35) & 63))) == 0
                            || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 41) as usize) & 7)) } & (1u64 << ((h >> 44) & 63))) == 0
                        {
                            continue;
                        }
                    }
                    let sh = ((h >> 58) as usize) & (NSH - 1);
                    if sh_maps[sh].get(key).is_some() || pair_sh_maps[sh].get(key).is_some() {
                        out.push(key);
                    }
                }
            }
        });
        let mut sh_maps = sh_maps;
        let mut pair_sh_maps = pair_sh_maps;
        for part in dup_parts {
            for key in part {
                let h = Km::<1>([key]).hash();
                let sh = ((h >> 58) as usize) & (NSH - 1);
                if sh_maps[sh].get(key).is_some() {
                    sh_maps[sh].insert_unique(key, MULTI_VAL);
                }
                if pair_sh_maps[sh].get(key).is_some() {
                    pair_sh_maps[sh].insert_unique(key, MULTI_VAL);
                }
            }
        }

        #[inline]
        fn push_hit(
            val: u64,
            kp: usize,
            co: u8,
            rl: usize,
            ks: usize,
            exits: &mut Vec<(u32, isize)>,
            enters: &mut Vec<(u32, isize)>,
        ) {
            let end = (val >> 17) as u32;
            let dist = ((val >> 1) & 0xFFFF) as isize;
            let eo = (val & 1) as u8;
            if co == eo {
                let tip_pos = (kp as isize) + (ks as isize) + dist;
                if tip_pos >= ks as isize && tip_pos < rl as isize {
                    if !exits.iter().any(|&(e, tp)| e == end && tp == tip_pos) {
                        exits.push((end, tip_pos));
                    }
                }
            } else {
                let start_pos = (kp as isize) - dist;
                if start_pos > 0 && (rl as isize - start_pos) >= ks as isize {
                    if !enters.iter().any(|&(e, sp)| e == end && sp == start_pos) {
                        enters.push((end, start_pos));
                    }
                }
            }
        }

        // Pass 3A: scan reads in parallel for strictly read-spanned dead-end overlaps & gaps
        // AND record which reads hit `sh_maps` so Pass 3B skips 95-99% of non-dead-end reads (100% bit-exact!).
        let min_delta = -((k - 1) as isize);
        let pair_vals_ref = &pair_vals;
        let sh_maps_ref = &sh_maps;
        let pair_sh_maps_ref = &pair_sh_maps;
        let min_rl_3a = ks * 2 + 10;
        let min_rl_3b = ks + 20;
        let min_rl_scan = if enable_2read { min_rl_3a.min(min_rl_3b) } else { min_rl_3a };
        let prop_parts: Vec<(Vec<(u32, u32, i16, Vec<u8>, u8)>, Vec<u32>)> = par_fold(
            reads.n(),
            4096,
            threads,
            || (Vec::new(), Vec::new()),
            |(out, hit_3b), a, b| {
            let mut rb = Vec::new();
            let mut mins = Vec::new();
            let mut exits: Vec<(u32, isize)> = Vec::new();
            let mut enters: Vec<(u32, isize)> = Vec::new();
            let mut sa = Vec::new();
            let mut sb = Vec::new();
            for r in a..b {
                if !reads.is_active(r) {
                    continue;
                }
                reads.get_into(r, &mut rb);
                let rl = rb.len();
                if rl < min_rl_scan {
                    continue;
                }
                exits.clear();
                enters.clear();
                let mut had_sh_hit = false;
                extract_st_mins(&rb, ks, &cks, &mut mins);
                let n_m = mins.len();
                for mi in 0..n_m {
                    if use_bf && mi + 8 < n_m {
                        let pk = unsafe { mins.get_unchecked(mi + 8).0 };
                        let ph = Km::<1>([pk]).hash();
                        let pblk = ((ph as usize) & bf_bmask) << 3;
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            let ptr = bf_ref.as_ptr().add(pblk);
                            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
                        }
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            let ptr = bf_ref.as_ptr().add(pblk) as *const i8;
                            std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                    let (key, kp, co) = unsafe { *mins.get_unchecked(mi) };
                    let h = Km::<1>([key]).hash();
                    if use_bf {
                        let blk = ((h as usize) & bf_bmask) << 3;
                        if (unsafe { *bf_ref.get_unchecked(blk + (((h >> 23) as usize) & 7)) } & (1u64 << ((h >> 26) & 63))) == 0
                            || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 32) as usize) & 7)) } & (1u64 << ((h >> 35) & 63))) == 0
                            || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 41) as usize) & 7)) } & (1u64 << ((h >> 44) & 63))) == 0
                        {
                            continue;
                        }
                    }
                    let sh = ((h >> 58) as usize) & (NSH - 1);
                    if let Some(val) = sh_maps_ref[sh].get(key) {
                        if val != MULTI_VAL {
                            had_sh_hit = true;
                            if rl >= min_rl_3a {
                                push_hit(val, kp, co, rl, ks, &mut exits, &mut enters);
                            }
                        }
                    }
                    if rl >= min_rl_3a {
                        if let Some(pidx) = pair_sh_maps_ref[sh].get(key) {
                            if pidx != MULTI_VAL {
                                let (p0, p1) = pair_vals_ref[pidx as usize];
                                push_hit(p0, kp, co, rl, ks, &mut exits, &mut enters);
                                push_hit(p1, kp, co, rl, ks, &mut exits, &mut enters);
                            }
                        }
                    }
                }
                if enable_2read && had_sh_hit && rl >= min_rl_3b {
                    hit_3b.push(r as u32);
                }
                if rl < min_rl_3a || exits.is_empty() || enters.is_empty() || exits.len() > 8 || enters.len() > 8 {
                    continue;
                }
                for &(ea, tip_a) in &exits {
                    let ua = (ea >> 1) as usize;
                    let side_a = (ea & 1) as usize;
                    let la = nodes_ref[ua].seq.len();
                    let ov_a = (tip_a as usize).min(la);
                    if ov_a < ks {
                        continue;
                    }
                    sa.clear();
                    if side_a == 1 {
                        sa.extend_from_slice(&nodes_ref[ua].seq[la - ov_a..]);
                    } else {
                        for idx in (0..ov_a).rev() {
                            let bb = nodes_ref[ua].seq[idx];
                            sa.push(if bb < 4 { 3 - bb } else { 4 });
                        }
                    }
                    let ra_start = (tip_a as usize) - ov_a;
                    if rb[ra_start..tip_a as usize] != sa[..] {
                        continue;
                    }
                    for &(eb, start_b) in &enters {
                        let ub = (eb >> 1) as usize;
                        if ua == ub {
                            continue;
                        }
                        let delta = start_b - tip_a;
                        if delta < min_delta || delta > MAX_GAP {
                            continue;
                        }
                        let side_b = (eb & 1) as usize;
                        let lb = nodes_ref[ub].seq.len();
                        let ov_b = (rl - start_b as usize).min(lb);
                        if ov_b < ks {
                            continue;
                        }
                        // STRICT READ-SPAN GUARD on overlaps: read MUST extend >= 5 bp uniquely on BOTH
                        // sides beyond the overlap interval [start_b .. tip_a] -> ZERO unspanned overlaps!
                        if delta < 0 {
                            if (ra_start as isize) + 5 > start_b || tip_a + 5 > start_b + (ov_b as isize) {
                                continue;
                            }
                        }
                        sb.clear();
                        if side_b == 0 {
                            sb.extend_from_slice(&nodes_ref[ub].seq[..ov_b]);
                        } else {
                            for idx in (lb - ov_b..lb).rev() {
                                let bb = nodes_ref[ub].seq[idx];
                                sb.push(if bb < 4 { 3 - bb } else { 4 });
                            }
                        }
                        if rb[start_b as usize..start_b as usize + ov_b] != sb[..] {
                            continue;
                        }
                        if delta < 0 {
                            let ovl = (-delta) as usize;
                            if ovl > la || ovl > lb {
                                continue;
                            }
                            let mut ok_ovl = true;
                            for t in 0..ovl {
                                let ba = if side_a == 1 {
                                    nodes_ref[ua].seq[la - ovl + t]
                                } else {
                                    let bb = nodes_ref[ua].seq[ovl - 1 - t];
                                    if bb < 4 { 3 - bb } else { 4 }
                                };
                                let bb2 = if side_b == 0 {
                                    nodes_ref[ub].seq[t]
                                } else {
                                    let bb = nodes_ref[ub].seq[lb - 1 - t];
                                    if bb < 4 { 3 - bb } else { 4 }
                                };
                                if ba != bb2 || ba > 3 {
                                    ok_ovl = false;
                                    break;
                                }
                            }
                            if !ok_ovl {
                                continue;
                            }
                        }
                        let bridge = if delta > 0 {
                            let sl = &rb[tip_a as usize..start_b as usize];
                            if sl.iter().any(|&bb| bb > 3) {
                                continue;
                            }
                            sl.to_vec()
                        } else {
                            Vec::new()
                        };
                        let q_code = if delta > 0 {
                            reads.min_qual_range(r, tip_a as usize, start_b as usize)
                        } else {
                            reads
                                .base_qual(r, (start_b as usize).saturating_sub(1))
                                .min(reads.base_qual(r, (tip_a as usize).min(rl - 1)))
                        };
                        if ea < eb {
                            out.push((ea, eb, delta as i16, bridge, q_code));
                        } else {
                            out.push((eb, ea, delta as i16, rc_codes(&bridge), q_code));
                        }
                    }
                }
            }
        });
        drop(pair_sh_maps);
        drop(pair_vals);

        let eff_rl = reads.read_len.max(k + 1);
        let mut stitch_adj: Vec<Option<(u32, i16, Vec<u8>)>> = vec![None; 2 * n];
        let mut n_accepted = 0usize;

        let tot_p: usize = prop_parts.iter().map(|v| v.0.len()).sum();
        let tot_hr: usize = prop_parts.iter().map(|v| v.1.len()).sum();
        let mut props: Vec<(u32, u32, i16, Vec<u8>, u8)> = Vec::with_capacity(tot_p);
        let mut hit_reads_3b: Vec<u32> = Vec::with_capacity(tot_hr);
        for (p, hr) in prop_parts {
            props.extend(p);
            hit_reads_3b.extend(hr);
        }
        if tot_p > 0 {
            props.sort_unstable_by(|x, y| {
                x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)).then(x.3.cmp(&y.3))
            });

            // Aggregate votes per (ea, eb, delta) + smooth Poisson+Phred LLR gate
            let mut pair_cands: Vec<(u32, u32, i16, u32, Vec<u8>)> = Vec::new();
            let mut i = 0usize;
            while i < props.len() {
                let (ea, eb) = (props[i].0, props[i].1);
                let mut j = i;
                let mut best_d: i16 = 0;
                let mut best_cnt: u32 = 0;
                let mut runner_cnt: u32 = 0;
                let mut best_br: Vec<u8> = Vec::new();
                let mut best_q: u8 = 0;
                while j < props.len() && props[j].0 == ea && props[j].1 == eb {
                    let d = props[j].2;
                    let mut m = j;
                    let mut d_cnt = 0u32;
                    let mut top_b_cnt = 0u32;
                    let mut top_b: Vec<u8> = Vec::new();
                    let mut top_q: u8 = 0;
                    while m < props.len() && props[m].0 == ea && props[m].1 == eb && props[m].2 == d {
                        let br = &props[m].3;
                        let mut q = m;
                        let mut max_q = props[m].4;
                        while q < props.len() && props[q].0 == ea && props[q].1 == eb && props[q].2 == d && props[q].3 == *br {
                            if props[q].4 > max_q {
                                max_q = props[q].4;
                            }
                            q += 1;
                        }
                        let c = (q - m) as u32;
                        d_cnt += c;
                        if c > top_b_cnt {
                            top_b_cnt = c;
                            top_b = br.clone();
                            top_q = max_q;
                        }
                        m = q;
                    }
                    if d_cnt > best_cnt {
                        runner_cnt = best_cnt;
                        best_cnt = d_cnt;
                        best_d = d;
                        best_br = top_b;
                        best_q = top_q;
                    } else if d_cnt > runner_cnt {
                        runner_cnt = d_cnt;
                    }
                    j = m;
                }
                if best_cnt >= 3 * runner_cnt {
                    let ca = self.nodes[(ea >> 1) as usize].cov();
                    let cb = self.nodes[(eb >> 1) as usize].cov();
                    let span_bp = if best_d < 0 {
                        ((-best_d) as usize) + 10
                    } else {
                        2 * ks + best_d as usize
                    };
                    let llr = crate::table::bridge_poisson_phred_llr(
                        best_cnt, ca, cb, span_bp, eff_rl, k, best_q,
                    );
                    if llr_min <= -1e8 || llr >= llr_min {
                        pair_cands.push((ea, eb, best_d, best_cnt, best_br));
                    }
                }
                i = j;
            }
            drop(props);

            // Strict mutual-best per dead end (votes >= 3 * runner_up)
            let mut best_for: Vec<(u32, u32, u32)> = vec![(u32::MAX, 0, 0); 2 * n];
            for &(ea, eb, _d, cnt, _) in &pair_cands {
                for (me, other) in [(ea as usize, eb), (eb as usize, ea)] {
                    let cur = &mut best_for[me];
                    if cnt > cur.1 {
                        cur.2 = cur.1;
                        cur.1 = cnt;
                        cur.0 = other;
                    } else if cnt > cur.2 {
                        cur.2 = cnt;
                    }
                }
            }

            for (ea, eb, d, cnt, br) in pair_cands {
                let ba = best_for[ea as usize];
                let bb = best_for[eb as usize];
                if ba.0 == eb && bb.0 == ea && cnt >= 3 * ba.2 && cnt >= 3 * bb.2 {
                    if stitch_adj[ea as usize].is_none() && stitch_adj[eb as usize].is_none() {
                        stitch_adj[ea as usize] = Some((eb, d, br.clone()));
                        stitch_adj[eb as usize] = Some((ea, d, rc_codes(&br)));
                        n_accepted += 1;
                    }
                }
            }
        }

        // Pass 3B: Closed-Loop 2-Read Dead-End Bridging (strict 0-mm overhang consensus + exact unique overlap >= 25 bp)
        if enable_2read {
            let mut need_2r = vec![false; 2 * n];
            let mut n_need = 0usize;
            for e in 0..2 * n {
                if is_dead[e] && stitch_adj[e].is_none() && self.nodes[e >> 1].cov() <= 8.0 {
                    need_2r[e] = true;
                    n_need += 1;
                }
            }
            if n_need >= 2 && !hit_reads_3b.is_empty() {
                let need_ref = &need_2r;
                let sh_ref = &sh_maps;
                let hit_ref = &hit_reads_3b;
                let ovh_parts: Vec<Vec<(u32, Vec<u8>)>> = par_fold(hit_ref.len(), 1024, threads, Vec::new, |out, a, b| {
                    let mut rb = Vec::new();
                    let mut mins = Vec::new();
                    let mut exits: Vec<(u32, isize)> = Vec::new();
                    let mut enters: Vec<(u32, isize)> = Vec::new();
                    let mut sa = Vec::new();
                    for idx_r in a..b {
                        let r = hit_ref[idx_r] as usize;
                        reads.get_into(r, &mut rb);
                        let rl = rb.len();
                        exits.clear();
                        enters.clear();
                        extract_st_mins(&rb, ks, &cks, &mut mins);
                        for &(key, kp, co) in &mins {
                            let h = Km::<1>([key]).hash();
                            if use_bf {
                                let blk = ((h as usize) & bf_bmask) << 3;
                                if (unsafe { *bf_ref.get_unchecked(blk + (((h >> 23) as usize) & 7)) } & (1u64 << ((h >> 26) & 63))) == 0
                                    || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 32) as usize) & 7)) } & (1u64 << ((h >> 35) & 63))) == 0
                                    || (unsafe { *bf_ref.get_unchecked(blk + (((h >> 41) as usize) & 7)) } & (1u64 << ((h >> 44) & 63))) == 0
                                {
                                    continue;
                                }
                            }
                            let sh = ((h >> 58) as usize) & (NSH - 1);
                            if let Some(val) = sh_ref[sh].get(key) {
                                if val != MULTI_VAL {
                                    let end = (val >> 17) as usize;
                                    if need_ref[end] {
                                        push_hit(val, kp, co, rl, ks, &mut exits, &mut enters);
                                    }
                                }
                            }
                        }
                        for &(ea, tip_a) in &exits {
                            let ta = tip_a as usize;
                            if rl < ta + 20 {
                                continue;
                            }
                            let ovh = &rb[ta..rl];
                            if ovh.iter().any(|&bb| bb > 3) || reads.min_qual_range(r, ta, rl) < 2 {
                                continue;
                            }
                            let ua = (ea >> 1) as usize;
                            let side_a = (ea & 1) as usize;
                            let la = nodes_ref[ua].seq.len();
                            let ov_a = ta.min(la);
                            if ov_a < ks {
                                continue;
                            }
                            sa.clear();
                            if side_a == 1 {
                                sa.extend_from_slice(&nodes_ref[ua].seq[la - ov_a..]);
                            } else {
                                for idx in (0..ov_a).rev() {
                                    let bb = nodes_ref[ua].seq[idx];
                                    sa.push(if bb < 4 { 3 - bb } else { 4 });
                                }
                            }
                            if rb[ta - ov_a..ta] == sa[..] {
                                out.push((ea, ovh.to_vec()));
                            }
                        }
                        for &(eb, start_b) in &enters {
                            let sb_pos = start_b as usize;
                            if sb_pos < 20 {
                                continue;
                            }
                            let ovh_raw = &rb[0..sb_pos];
                            if ovh_raw.iter().any(|&bb| bb > 3) || reads.min_qual_range(r, 0, sb_pos) < 2 {
                                continue;
                            }
                            let ub = (eb >> 1) as usize;
                            let side_b = (eb & 1) as usize;
                            let lb = nodes_ref[ub].seq.len();
                            let ov_b = (rl - sb_pos).min(lb);
                            if ov_b < ks {
                                continue;
                            }
                            sa.clear();
                            if side_b == 0 {
                                sa.extend_from_slice(&nodes_ref[ub].seq[..ov_b]);
                            } else {
                                for idx in (lb - ov_b..lb).rev() {
                                    let bb = nodes_ref[ub].seq[idx];
                                    sa.push(if bb < 4 { 3 - bb } else { 4 });
                                }
                            }
                            if rb[sb_pos..sb_pos + ov_b] == sa[..] {
                                out.push((eb, rc_codes(ovh_raw)));
                            }
                        }
                    }
                });

                let tot_o: usize = ovh_parts.iter().map(|v| v.len()).sum();
                if tot_o >= 2 {
                    let mut ovhs: Vec<(u32, Vec<u8>)> = Vec::with_capacity(tot_o);
                    for p in ovh_parts {
                        ovhs.extend(p);
                    }
                    ovhs.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(y.1.len().cmp(&x.1.len())).then(x.1.cmp(&y.1)));

                    // Strict 0-mismatch consensus per dead end: abstain on ANY mismatch!
                    let min_ovl: usize = ks.max(25);
                    let mut ext: Vec<Option<Vec<u8>>> = vec![None; 2 * n];
                    let mut active_ends: Vec<u32> = Vec::new();
                    let mut i = 0usize;
                    while i < ovhs.len() {
                        let e = ovhs[i].0;
                        let mut j = i + 1;
                        while j < ovhs.len() && ovhs[j].0 == e {
                            j += 1;
                        }
                        let best = &ovhs[i].1;
                        if best.len() >= min_ovl {
                            let mut conflict = false;
                            for t in (i + 1)..j {
                                let o = &ovhs[t].1;
                                if best[..o.len()] != o[..] {
                                    conflict = true;
                                    break;
                                }
                            }
                            if !conflict {
                                ext[e as usize] = Some(best.clone());
                                active_ends.push(e);
                            }
                        }
                        i = j;
                    }
                    drop(ovhs);

                    if active_ends.len() >= 2 {
                        // Index all canonical `ks`-mers of conflict-free overhangs
                        let mut kidx: Vec<(u64, u32, u16, u8)> = Vec::new();
                        for &e in &active_ends {
                            let seq = ext[e as usize].as_ref().unwrap();
                            let mut x = Okm::<1>::new();
                            for (p, &b) in seq.iter().enumerate() {
                                x.push(b, &cks);
                                if p + 1 >= ks {
                                    let (ck, co) = x.canon();
                                    kidx.push((ck.0[0], e, (p + 1 - ks) as u16, co));
                                }
                            }
                        }
                        kidx.sort_unstable();

                        // Match opposing overhang pairs with exact 0-mm overlap >= min_ovl
                        let mut cands_2r: Vec<(u32, u32, u16)> = Vec::new();
                        let mut i = 0usize;
                        while i < kidx.len() {
                            let key = kidx[i].0;
                            let mut j = i + 1;
                            while j < kidx.len() && kidx[j].0 == key {
                                j += 1;
                            }
                            if j - i >= 2 && j - i <= 4 {
                                for a_i in i..j {
                                    for b_i in (a_i + 1)..j {
                                        let (_, e0, p0, o0) = kidx[a_i];
                                        let (_, e1, p1, o1) = kidx[b_i];
                                        if (e0 >> 1) == (e1 >> 1) || o0 == o1 {
                                            continue;
                                        }
                                        let (ea, pa, eb, pb) = if e0 < e1 {
                                            (e0, p0 as usize, e1, p1 as usize)
                                        } else {
                                            (e1, p1 as usize, e0, p0 as usize)
                                        };
                                        let delta = pa + pb + ks;
                                        if delta == 0 || delta > 220 {
                                            continue;
                                        }
                                        cands_2r.push((ea, eb, delta as u16));
                                    }
                                }
                            }
                            i = j;
                        }
                        drop(kidx);
                        cands_2r.sort_unstable();
                        cands_2r.dedup();

                        // Verify full 0-mismatch overlap & node-tip consistency + depth ratio
                        let mut verified_2r: Vec<(u32, u32, usize)> = Vec::new();
                        let mut deg_2r: Vec<u32> = vec![0; 2 * n];
                        for (ea, eb, d_u16) in cands_2r {
                            let delta = d_u16 as usize;
                            let ex_a = ext[ea as usize].as_ref().unwrap();
                            let ex_b = ext[eb as usize].as_ref().unwrap();
                            let la = ex_a.len();
                            let lb = ex_b.len();
                            if la + lb < delta + min_ovl {
                                continue;
                            }
                            let ov_lo = delta.saturating_sub(lb);
                            let ov_hi = la.min(delta);
                            if ov_hi <= ov_lo || (ov_hi - ov_lo) < min_ovl {
                                continue;
                            }
                            let mut ok = true;
                            for t in ov_lo..ov_hi {
                                if ex_a[t] != 3 - ex_b[delta - 1 - t] {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                continue;
                            }
                            // If ex_a extends past delta, verify match against ub's entering prefix
                            if la > delta {
                                let ub = (eb >> 1) as usize;
                                let sb_side = (eb & 1) as usize;
                                let nlb = self.nodes[ub].seq.len();
                                let chk = (la - delta).min(nlb);
                                for t in 0..chk {
                                    let nb_base = if sb_side == 0 {
                                        self.nodes[ub].seq[t]
                                    } else {
                                        let bb = self.nodes[ub].seq[nlb - 1 - t];
                                        if bb < 4 { 3 - bb } else { 4 }
                                    };
                                    if ex_a[delta + t] != nb_base {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            // If ex_b extends past delta, verify match against ua's exiting suffix
                            if ok && lb > delta {
                                let ua = (ea >> 1) as usize;
                                let sa_side = (ea & 1) as usize;
                                let nla = self.nodes[ua].seq.len();
                                let chk = (lb - delta).min(nla);
                                for t in 0..chk {
                                    let na_base = if sa_side == 1 {
                                        self.nodes[ua].seq[nla - 1 - t]
                                    } else {
                                        let bb = self.nodes[ua].seq[t];
                                        if bb < 4 { 3 - bb } else { 4 }
                                    };
                                    if 3 - ex_b[delta + t] != na_base {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                continue;
                            }
                            let ca = self.nodes[(ea >> 1) as usize].cov();
                            let cb = self.nodes[(eb >> 1) as usize].cov();
                            if ca.max(cb) > 4.0 * ca.min(cb).max(0.5) {
                                continue;
                            }
                            deg_2r[ea as usize] += 1;
                            deg_2r[eb as usize] += 1;
                            verified_2r.push((ea, eb, delta));
                        }

                        // Accept ONLY strictly unique 1-to-1 closed-loop bridges
                        for (ea, eb, delta) in verified_2r {
                            if deg_2r[ea as usize] == 1 && deg_2r[eb as usize] == 1 {
                                if stitch_adj[ea as usize].is_none() && stitch_adj[eb as usize].is_none() {
                                    let ex_a = ext[ea as usize].as_ref().unwrap();
                                    let ex_b = ext[eb as usize].as_ref().unwrap();
                                    let mut br = Vec::with_capacity(delta);
                                    let take_a = ex_a.len().min(delta);
                                    br.extend_from_slice(&ex_a[..take_a]);
                                    for t in take_a..delta {
                                        br.push(3 - ex_b[delta - 1 - t]);
                                    }
                                    stitch_adj[ea as usize] = Some((eb, delta as i16, br.clone()));
                                    stitch_adj[eb as usize] = Some((ea, delta as i16, rc_codes(&br)));
                                    n_accepted += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        drop(sh_maps);

        if n_accepted == 0 {
            return (0, FxHashMap::default());
        }

        // Merge stitched chains identically to `compact()`
        let mut visited = vec![false; n];
        let mut new_nodes: Vec<Node> = Vec::new();
        let mut new_of_old: Vec<(u32, u32, bool)> = vec![(u32::MAX, 0, false); n];
        let mut end_map: Vec<u32> = vec![u32::MAX; 2 * n];
        let mut chains_ends: Vec<(u32, u32)> = Vec::new();
        let mut n_merged_joins = 0usize;
        let mut stitched_spans: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();

        for u in 0..n {
            if !self.nodes[u].alive || visited[u] {
                continue;
            }
            // Walk left along stitch_adj to chain start
            let (mut cur, mut exit) = (u, 0usize);
            loop {
                let e = 2 * cur + exit;
                let Some((b, _, _)) = stitch_adj[e] else { break };
                let (v, s) = (b as usize >> 1, b as usize & 1);
                if v == cur || v == u || visited[v] {
                    break;
                }
                cur = v;
                exit = s ^ 1;
            }
            // Walk right from (cur, exit^1)
            let mut chain: Vec<(usize, bool, i16, Vec<u8>)> = vec![(cur, exit == 1, 0, Vec::new())];
            visited[cur] = true;
            let left_end = 2 * cur + exit;
            let mut out_end = 2 * cur + (exit ^ 1);
            loop {
                let Some((b, d, ref br)) = stitch_adj[out_end] else { break };
                let (v, s) = (b as usize >> 1, b as usize & 1);
                if visited[v] {
                    break;
                }
                chain.push((v, s == 1, d, br.clone()));
                visited[v] = true;
                out_end = 2 * v + (s ^ 1);
                n_merged_joins += 1;
            }
            let nid = new_nodes.len() as u32;
            let mut seq: Vec<u8> = Vec::new();
            let (mut sum, mut nk) = (0f64, 0u32);
            let mut prof: Vec<f32> = Vec::new();
            let mut segs: Vec<(u32, u32)> = if chain.len() > 1 { Vec::with_capacity(chain.len()) } else { Vec::new() };
            for (idx, &(v, flip, d, ref br)) in chain.iter().enumerate() {
                let nd = &self.nodes[v];
                new_of_old[v] = (nid, nk, flip);
                let s = if flip { rc_codes(&nd.seq) } else { nd.seq.clone() };
                let seg_len = s.len();
                let seg_start = if idx == 0 {
                    seq.extend_from_slice(&s);
                    0usize
                } else if d < 0 {
                    let ovl = (-d) as usize;
                    let st = seq.len().saturating_sub(ovl);
                    if ovl < s.len() {
                        seq.extend_from_slice(&s[ovl..]);
                    }
                    st
                } else {
                    if !br.is_empty() {
                        seq.extend_from_slice(br);
                    }
                    let st = seq.len();
                    seq.extend_from_slice(&s);
                    st
                };
                if chain.len() > 1 {
                    segs.push((seg_start as u32, (seg_start + seg_len).min(seq.len()) as u32));
                }
                sum += nd.sum;
                nk += nd.nk;
                if !nd.prof.is_empty() {
                    if prof.is_empty() {
                        prof = vec![0.0; nd.prof.len()];
                    }
                    for (aa, bb) in prof.iter_mut().zip(nd.prof.iter()) {
                        *aa += *bb;
                    }
                }
            }
            end_map[left_end] = 2 * nid;
            end_map[out_end] = 2 * nid + 1;
            chains_ends.push((left_end as u32, out_end as u32));
            if !segs.is_empty() {
                stitched_spans.insert(nid, segs);
            }
            new_nodes.push(Node { seq, sum, nk, alive: true, prof });
        }

        let mut new_adj: Vec<Vec<u32>> = vec![Vec::new(); 2 * new_nodes.len()];
        for (nid, &(le, re)) in chains_ends.iter().enumerate() {
            for (side, oe) in [(0usize, le), (1usize, re)] {
                let mut lst = Vec::new();
                for &b in &self.adj[oe as usize] {
                    let m = end_map[b as usize];
                    if m != u32::MAX {
                        lst.push(m);
                    }
                }
                new_adj[2 * nid + side] = lst;
            }
        }
        for t in 0..self.uloc.len() {
            let (nd, off, flip) = self.uloc[t];
            if nd == u32::MAX {
                continue;
            }
            let (nn, noff, nflip) = new_of_old[nd as usize];
            if nn == u32::MAX {
                self.uloc[t] = (u32::MAX, 0, false);
                continue;
            }
            let nko = self.nodes[nd as usize].nk;
            let nku = self.unk[t];
            let q0 = if !flip { off } else { off + nku - 1 };
            let q1 = if !flip { off + nku - 1 } else { off };
            let m = |q: u32| if !nflip { noff + q } else { noff + (nko - 1 - q) };
            let (a, b) = (m(q0), m(q1));
            self.uloc[t] = (nn, a.min(b), flip ^ nflip);
        }
        self.nodes = new_nodes;
        self.adj = new_adj;
        (n_merged_joins, stitched_spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_reads(seqs: &[&[u8]]) -> Reads {
        let mut seq = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for &s in seqs {
            off.push(nb as u64);
            for &b in s {
                if nb & 31 == 0 { seq.push(0u64); }
                *seq.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                nb += 1;
            }
            lens.push(s.len() as u16);
        }
        Reads {
            seq,
            q2: Vec::new(),
            off,
            lens,
            nmask: vec![0u64; (nb + 63) / 64 + 1],
            has_n: false,
            pair_sample: vec![0u16; seqs.len() / 2],
            nsamples: 1,
            read_len: seqs[0].len(),
            nbases: nb,
            active_pair: Vec::new(), retired_read: Vec::new(), q2_file: None, q2_words: 0,
        }
    }

    #[test]
    fn test_stitch_dead_ends_overlap_gap_and_determinism() {
        let mut gen = vec![0u8; 600];
        let mut st: u64 = 0xfeed_face_cafe_babe;
        for b in gen.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = ((st >> 60) & 3) as u8;
        }
        let mk_graph = || Graph {
            k: 119,
            nodes: vec![
                Node { seq: gen[0..200].to_vec(), sum: 100.0, nk: 82, alive: true, prof: Vec::new() },
                Node { seq: gen[160..360].to_vec(), sum: 100.0, nk: 82, alive: true, prof: Vec::new() },
                Node { seq: gen[385..585].to_vec(), sum: 100.0, nk: 82, alive: true, prof: Vec::new() },
            ],
            adj: vec![Vec::new(); 6],
            uloc: vec![(0, 0, false), (1, 0, false), (2, 0, false)],
            unk: vec![82, 82, 82],
        };
        let r0 = &gen[100..250];
        let r1 = &gen[300..450];
        let reads = pack_reads(&[r0, r1]);

        let mut g1 = mk_graph();
        let m1 = g1.stitch_dead_ends(&reads, 1);
        assert_eq!(m1, 2, "expected 2 dead-end stitches (1 overlap + 1 gap)");
        assert_eq!(g1.nodes.len(), 1);
        assert_eq!(g1.nodes[0].seq, gen[0..585], "stitched sequence must match true genome verbatim");

        let mut g4 = mk_graph();
        let m4 = g4.stitch_dead_ends(&reads, 4);
        assert_eq!(m4, m1);
        assert_eq!(g4.nodes[0].seq, g1.nodes[0].seq, "1t == 4t bit-exact determinism");
    }

    #[test]
    fn test_pop_microdiv_bubbles_equal_cov_snp_and_paralog_guard() {
        // k = 9: 1-SNP bubble (len = 2*k - 1 = 17) with equal 4x vs 4x coverage -> popped & cov conserved (8x)
        let k = 9usize;
        let left = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]; // len 12, suffix[4..12]=0,1,2,3,0,1,2,3
        let right = vec![3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0]; // len 12, prefix[0..8]=3,2,1,0,3,2,1,0
        let mut arm1 = left[left.len() - (k - 1)..].to_vec();
        arm1.push(0); // SNP = A
        arm1.extend_from_slice(&right[..k - 1]);
        let mut arm2 = left[left.len() - (k - 1)..].to_vec();
        arm2.push(2); // SNP = G
        arm2.extend_from_slice(&right[..k - 1]);

        let mk = |seq: Vec<u8>, cov: f64| {
            let nk = (seq.len() + 1 - k) as u32;
            Node { seq, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
        };
        let mut g = Graph {
            k,
            nodes: vec![mk(left.clone(), 8.0), mk(arm1, 4.0), mk(arm2, 4.0), mk(right.clone(), 8.0)],
            adj: vec![
                vec![], vec![2, 4], // node 0 right -> node 1 left (2), node 2 left (4)
                vec![1], vec![6],   // node 1 left <- 0R, right -> 3L (6)
                vec![1], vec![6],   // node 2 left <- 0R, right -> 3L (6)
                vec![3, 5], vec![], // node 3 left <- 1R (3), 2R (5)
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let popped = g.pop_microdiv_bubbles(3 * k);
        assert_eq!(popped, 1, "equal-cov 1-SNP bubble must be popped");
        assert!(g.nodes[1].alive && !g.nodes[2].alive, "deterministic lex tie-break keeps arm1");
        assert!((g.nodes[1].cov() - 8.0).abs() < 1e-6, "coverage conserved 4+4=8x");
        g.compact();
        assert_eq!(g.nodes.len(), 1, "bubble collapses cleanly into 1 compacted node");

        // Now test divergent paralog bubble (>50% interior divergence, len=26 <= 3*k=27) -> MUST NOT be popped!
        let mut p1 = left[left.len() - (k - 1)..].to_vec();
        p1.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        p1.extend_from_slice(&right[..k - 1]);
        let mut p2 = left[left.len() - (k - 1)..].to_vec();
        p2.extend_from_slice(&[3, 3, 3, 3, 3, 3, 3, 3, 3, 3]);
        p2.extend_from_slice(&right[..k - 1]);
        let mut g2 = Graph {
            k,
            nodes: vec![mk(left, 8.0), mk(p1, 5.0), mk(p2, 3.0), mk(right, 8.0)],
            adj: vec![
                vec![], vec![2, 4],
                vec![1], vec![6],
                vec![1], vec![6],
                vec![3, 5], vec![],
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let popped2 = g2.pop_microdiv_bubbles(3 * k);
        assert_eq!(popped2, 0, "divergent paralog bubble must NOT be popped");
        assert!(g2.nodes[1].alive && g2.nodes[2].alive);
    }

    #[test]
    fn test_stitch_dead_ends_large_overlap_115bp_and_unspanned_guard() {
        let mut gen = vec![0u8; 500];
        let mut st: u64 = 0x1357_2468_9abc_def0;
        for b in gen.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = ((st >> 60) & 3) as u8;
        }
        // Two dead-end nodes overlapping by 115 bp ([100..215]) at k=119 (previously 0% recoverable on 150bp reads!)
        let mk_g = || Graph {
            k: 119,
            nodes: vec![
                Node { seq: gen[0..215].to_vec(), sum: 194.0, nk: 97, alive: true, prof: Vec::new() },
                Node { seq: gen[100..315].to_vec(), sum: 194.0, nk: 97, alive: true, prof: Vec::new() },
            ],
            adj: vec![Vec::new(); 4],
            uloc: vec![(0, 0, false), (1, 0, false)],
            unk: vec![97, 97],
        };
        // 1) Read spanning [85..235] (15 bp before overlap, 115 bp overlap, 20 bp after overlap) -> MUST stitch!
        let r_span = &gen[85..235];
        let reads_ok = pack_reads(&[r_span, r_span]);
        let mut g_ok = mk_g();
        let m_ok = g_ok.stitch_dead_ends(&reads_ok, 2);
        assert_eq!(m_ok, 1, "read-spanned 115 bp overlap on 150 bp read MUST stitch");
        assert_eq!(g_ok.nodes.len(), 1);
        assert_eq!(g_ok.nodes[0].seq, gen[0..315]);

        // 2) Unspanned reads stopping strictly inside the overlap -> MUST NOT stitch!
        let r_left_only = &gen[50..200];  // ends before tip_a=215
        let r_right_only = &gen[115..265]; // starts after start_b=100
        let reads_unsp = pack_reads(&[r_left_only, r_right_only]);
        let mut g_unsp = mk_g();
        let m_unsp = g_unsp.stitch_dead_ends(&reads_unsp, 2);
        assert_eq!(m_unsp, 0, "unspanned 115 bp overlap MUST NOT stitch");
        assert_eq!(g_unsp.nodes.len(), 2);
    }

    #[test]
    fn test_stitch_dead_ends_2read_closed_loop_and_conflict_abstain() {
        let mut gen = vec![0u8; 600];
        let mut st: u64 = 0xaaaa_bbbb_cccc_dddd;
        for b in gen.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = ((st >> 60) & 3) as u8;
        }
        // Gap of 120 bp ([200..320]) — impossible for 1 read of 150 bp, bridged by 2 reads overlapping by 40 bp!
        let mk_g = || Graph {
            k: 119,
            nodes: vec![
                Node { seq: gen[0..200].to_vec(), sum: 164.0, nk: 82, alive: true, prof: Vec::new() },
                Node { seq: gen[320..520].to_vec(), sum: 164.0, nk: 82, alive: true, prof: Vec::new() },
            ],
            adj: vec![Vec::new(); 4],
            uloc: vec![(0, 0, false), (1, 0, false)],
            unk: vec![82, 82],
        };
        let r0 = &gen[130..280]; // 70 bp on node0, 80 bp overhang [200..280]
        let r1 = &gen[240..390]; // 80 bp overhang [240..320], 70 bp on node1
        let reads_ok = pack_reads(&[r0, r1]);
        let mut g_ok = mk_g();
        let m_ok = g_ok.stitch_dead_ends(&reads_ok, 2);
        assert_eq!(m_ok, 1, "2-read closed-loop bridge (40 bp overlap) must stitch");
        assert_eq!(g_ok.nodes.len(), 1);
        assert_eq!(g_ok.nodes[0].seq, gen[0..520]);

        // Add conflicting overhang read on node0 -> MUST ABSTAIN (0 merges)!
        let mut r0_bad = r0.to_vec();
        r0_bad[85] = (r0_bad[85] + 1) & 3;
        let reads_cf = pack_reads(&[r0, &r0_bad, r1, r1]);
        let mut g_cf = mk_g();
        let m_cf = g_cf.stitch_dead_ends(&reads_cf, 2);
        assert_eq!(m_cf, 0, "conflicting overhang must strictly abstain");
        assert_eq!(g_cf.nodes.len(), 2);
    }

    #[test]
    fn test_pop_microdiv_superbubbles_2hop_and_paralog_guard() {
        // k = 7: 2-hop recombinant SNP diamond (u0 -> {u1, u2} -> {u3, u4} -> u5)
        let k = 7usize;
        let mk = |seq: Vec<u8>, cov: f64| {
            let nk = (seq.len() + 1 - k) as u32;
            Node { seq, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
        };
        let u0 = vec![0, 1, 2, 3, 0, 1, 2, 3]; // suffix[2..8] = [2,3,0,1,2,3]
        let u5 = vec![3, 2, 1, 0, 3, 2, 1, 0]; // prefix[0..6] = [3,2,1,0,3,2]
        // Shared mid junction k-1=6: [0,0,1,1,2,2]
        let u1 = vec![2, 3, 0, 1, 2, 3, 0, 0, 0, 1, 1, 2, 2]; // SNP1 = A
        let u2 = vec![2, 3, 0, 1, 2, 3, 2, 0, 0, 1, 1, 2, 2]; // SNP1 = G
        let u3 = vec![0, 0, 1, 1, 2, 2, 1, 3, 2, 1, 0, 3, 2]; // SNP2 = C
        let u4 = vec![0, 0, 1, 1, 2, 2, 3, 3, 2, 1, 0, 3, 2]; // SNP2 = T
        let mut g = Graph {
            k,
            nodes: vec![
                mk(u0, 10.0),
                mk(u1, 6.0),
                mk(u2, 4.0),
                mk(u3, 6.0),
                mk(u4, 4.0),
                mk(u5, 10.0),
            ],
            adj: vec![
                vec![], vec![2, 4],       // 0R -> 1L, 2L
                vec![1], vec![6, 8],      // 1L <- 0R; 1R -> 3L, 4L
                vec![1], vec![6, 8],      // 2L <- 0R; 2R -> 3L, 4L
                vec![3, 5], vec![10],     // 3L <- 1R, 2R; 3R -> 5L
                vec![3, 5], vec![10],     // 4L <- 1R, 2R; 4R -> 5L
                vec![7, 9], vec![],       // 5L <- 3R, 4R
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let n_pop = g.pop_microdiv_superbubbles(12, 5 * k, 15);
        assert_eq!(n_pop, 2, "2-hop recombinant SNP diamond must pop 2 weaker nodes");
        assert!(g.nodes[1].alive && g.nodes[3].alive && !g.nodes[2].alive && !g.nodes[4].alive);
        g.compact();
        assert_eq!(g.nodes.len(), 1, "collapsed 2-hop diamond compacts to 1 node");
    }

    #[test]
    fn test_remove_tips_and_low_local_ultra_low_ratio_cook2024() {
        let k = 119usize;
        let mk = |len: usize, cov: f64| {
            let nk = (len + 1 - k) as u32;
            Node { seq: vec![0u8; len], sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
        };
        // Node 0 (250x) -> Node 1 (250x) + dead-end error tip Node 2 (314bp, 1.0x)
        // Plus Node 3 (6x) -> Node 4 (6x) + low-depth tip Node 5 (314bp, 2.0x) that MUST survive!
        let mut g = Graph {
            k,
            nodes: vec![
                mk(500, 250.0), mk(500, 250.0), mk(314, 1.0),
                mk(500, 6.0),   mk(500, 6.0),   mk(314, 2.0),
            ],
            adj: vec![
                vec![], vec![2, 4],
                vec![1], vec![],
                vec![1], vec![],
                vec![], vec![8, 10],
                vec![7], vec![],
                vec![7], vec![],
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let t = g.remove_tips(2 * k);
        assert_eq!(t, 1, "only the 1.0x tip on 250x node should be deleted");
        assert!(!g.nodes[2].alive && g.nodes[5].alive);
    }

    #[test]
    fn test_pop_microdiv_paths_and_tips_and_halo_unlink() {
        // 1) Open braided 2-hop SNP chain with an external branch (not a closed superbubble!)
        //    pop_microdiv_paths unlinks the weaker arm -> remove_microdiv_tips cleans it!
        let k = 7usize;
        let mk = |seq: Vec<u8>, cov: f64| {
            let nk = (seq.len() + 1 - k) as u32;
            Node { seq, sum: cov * nk as f64, nk, alive: true, prof: Vec::new() }
        };
        let u0 = vec![0, 1, 2, 3, 0, 1, 2, 3];
        let u5 = vec![3, 2, 1, 0, 3, 2, 1, 0];
        let u1 = vec![2, 3, 0, 1, 2, 3, 0, 0, 0, 1, 1, 2, 2]; // strong arm hop1
        let u2 = vec![2, 3, 0, 1, 2, 3, 2, 0, 0, 1, 1, 2, 2]; // weak arm hop1
        let u3 = vec![0, 0, 1, 1, 2, 2, 1, 3, 2, 1, 0, 3, 2]; // strong arm hop2
        let u4 = vec![0, 0, 1, 1, 2, 2, 3, 3, 2, 1, 0, 3, 2]; // weak arm hop2
        let side_tip = vec![0, 0, 1, 1, 2, 2, 3, 3, 3, 1, 1, 2, 2]; // extra side dead-end off u2 so superbubble isn't closed
        let mut g = Graph {
            k,
            nodes: vec![
                mk(u0, 20.0), mk(u1, 12.0), mk(u2, 8.0), mk(u3, 12.0), mk(u4, 8.0), mk(u5, 20.0), mk(side_tip, 2.0),
            ],
            adj: vec![
                vec![], vec![2, 4],           // 0R -> 1L, 2L
                vec![1], vec![6],             // 1L <- 0R; 1R -> 3L
                vec![1], vec![8, 12],         // 2L <- 0R; 2R -> 4L, 6L (external side tip breaks closed superbubble!)
                vec![3], vec![10],            // 3L <- 1R; 3R -> 5L
                vec![5], vec![10],            // 4L <- 2R; 4R -> 5L
                vec![7, 9], vec![],           // 5L <- 3R, 4R
                vec![5], vec![],              // 6L <- 2R (dead end)
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let n_un = g.pop_microdiv_paths(15 * k, 15);
        assert!(n_un >= 1, "open braided microdiv chain must unlink weak arm");
        g.remove_tips(2 * k);
        g.compact();
        g.remove_microdiv_tips(15 * k, 15);
        g.compact();
        assert_eq!(g.nodes.len(), 1, "braided chain unzips cleanly into 1 node when invoked directly");

        // 2) 2-node 1.8x error chain hanging off 150x phage node -> unlink_low_ratio_halos severs it!
        let mut g2 = Graph {
            k: 119,
            nodes: vec![
                Node { seq: vec![0u8; 500], sum: 150.0 * 382.0, nk: 382, alive: true, prof: Vec::new() },
                Node { seq: vec![0u8; 500], sum: 150.0 * 382.0, nk: 382, alive: true, prof: Vec::new() },
                Node { seq: vec![0u8; 170], sum: 1.8 * 52.0, nk: 52, alive: true, prof: Vec::new() },
                Node { seq: vec![0u8; 170], sum: 1.8 * 52.0, nk: 52, alive: true, prof: Vec::new() },
            ],
            adj: vec![
                vec![], vec![2, 4], // 0R -> 1L (150x), 2L (1.8x)
                vec![1, 7], vec![], // 1L <- 0R (150x), 3R (1.8x)
                vec![1], vec![6],   // 2L <- 0R, 2R -> 3L (1.8x)
                vec![5], vec![2],   // 3L <- 2R, 3R -> 1L (150x) -> 2-node error loop!
            ],
            uloc: Vec::new(),
            unk: Vec::new(),
        };
        let n_h = g2.unlink_low_ratio_halos(2 * 119, 0.08);
        assert_eq!(n_h, 2, "both ends of 2-node 1.8x error halo on 150x node must unlink");
        assert_eq!(g2.adj[1], vec![2], "150x edge 0R -> 1L preserved intact");
    }
}
