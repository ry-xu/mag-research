//! Native Rust `WalkTracer` (`walks.py`), contig spelling (`readout.py`), and 6-frame ORF coding density (`replicon_filter.py`).
//!
//! Bit-exact port of `opus_onephase.walks.WalkTracer`:
//!   * Cavity residual copy budget (MAP c=1..8) + legacy depth-ratio budget
//!   * Circular closure guard, micro-tip stripping, cavity flow pruning, 1-hop & 0-node indel bubbles
//!   * Closed bounded-BFS superbubble popping (exact tie-breaks)
//!   * Medium dead-end tip bypass + PE-window 2-hop look-ahead
//!   * Redundant side-branch suppression (`drop_redundant`)
//!   * Scaffold-graph walk-end joining (`join_walks`: `all`, `anchored`, `two_copy`)
//!   * Multi-core batch tracing across polymers via `std::thread::scope`

use std::collections::{HashMap, HashSet, VecDeque};
use std::thread;

use crate::tnf::{resolve_threads, BASE_LUT};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WalkStatsC {
    pub cavity_cn_raised: i64,
    pub stop_circular: i64,
    pub stop_deadend_graph: i64,
    pub stop_budget_exhausted: i64,
    pub stop_no_inbin_nbr: i64,
    pub bypass_tip: i64,
    pub flow_prune: i64,
    pub stop_lowflow_spur: i64,
    pub pop_bubble: i64,
    pub pop_indel_bubble: i64,
    pub pop_superbubble: i64,
    pub bypass_med_tip: i64,
    pub stop_ambig_2: i64,
    pub stop_ambig_3: i64,
    pub stop_ambig_4: i64,
    pub drop_redundant_branch: i64,
    pub join_refused_unanchored: i64,
    pub join_unique_direct: i64,
    pub join_unique_path: i64,
    pub join_pe_direct: i64,
    pub join_pe_path: i64,
    pub join_span_direct: i64,
    pub join_span_path: i64,
    pub walks_before_join: i64,
    pub walks_after_join: i64,
    pub repeat_spanned: i64,
    pub stop_repeat_used: i64,
    pub repeat_forced: i64,
    pub stop_repeat_unspanned: i64,
    pub drop_repeat_copy: i64,
    pub join_forced: i64,
    // c28 (F6 / F3 / F5)
    pub skip_zero_depth: i64,
    pub xnodes: i64,
    pub stop_bridge_unspanned: i64,
    pub join_refused_bridge: i64,
    // c38 full-graph X-nodes
    pub xnodes_full: i64,
    pub xnode_spanned: i64,
    pub stop_xnode_foreign: i64,
    pub stop_xnode_unspanned: i64,
}

impl WalkStatsC {
    pub fn add_assign(&mut self, o: &WalkStatsC) {
        self.cavity_cn_raised += o.cavity_cn_raised;
        self.stop_circular += o.stop_circular;
        self.stop_deadend_graph += o.stop_deadend_graph;
        self.stop_budget_exhausted += o.stop_budget_exhausted;
        self.stop_no_inbin_nbr += o.stop_no_inbin_nbr;
        self.bypass_tip += o.bypass_tip;
        self.flow_prune += o.flow_prune;
        self.stop_lowflow_spur += o.stop_lowflow_spur;
        self.pop_bubble += o.pop_bubble;
        self.pop_indel_bubble += o.pop_indel_bubble;
        self.pop_superbubble += o.pop_superbubble;
        self.bypass_med_tip += o.bypass_med_tip;
        self.stop_ambig_2 += o.stop_ambig_2;
        self.stop_ambig_3 += o.stop_ambig_3;
        self.stop_ambig_4 += o.stop_ambig_4;
        self.drop_redundant_branch += o.drop_redundant_branch;
        self.join_refused_unanchored += o.join_refused_unanchored;
        self.join_unique_direct += o.join_unique_direct;
        self.join_unique_path += o.join_unique_path;
        self.join_pe_direct += o.join_pe_direct;
        self.join_pe_path += o.join_pe_path;
        self.join_span_direct += o.join_span_direct;
        self.join_span_path += o.join_span_path;
        self.walks_before_join += o.walks_before_join;
        self.walks_after_join += o.walks_after_join;
        self.repeat_spanned += o.repeat_spanned;
        self.stop_repeat_used += o.stop_repeat_used;
        self.repeat_forced += o.repeat_forced;
        self.stop_repeat_unspanned += o.stop_repeat_unspanned;
        self.drop_repeat_copy += o.drop_repeat_copy;
        self.join_forced += o.join_forced;
        self.skip_zero_depth += o.skip_zero_depth;
        self.xnodes += o.xnodes;
        self.stop_bridge_unspanned += o.stop_bridge_unspanned;
        self.join_refused_bridge += o.join_refused_bridge;
        self.xnodes_full += o.xnodes_full;
        self.xnode_spanned += o.xnode_spanned;
        self.stop_xnode_foreign += o.stop_xnode_foreign;
        self.stop_xnode_unspanned += o.stop_xnode_unspanned;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WalkTraceFlags {
    pub min_pe: f64,
    pub ratio: f64,
    pub max_steps: i32,
    pub enable_superbubble: i32,
    pub enable_med_tip: i32,
    pub enable_repeat_budget: i32,
    pub enable_flow_prune: i32,
    pub flow_lo: f64,
    pub flow_max_bp: i32,
    pub flow_zmax: f64,
    pub enable_join: i32,
    pub enable_redundant_drop: i32,
    pub legacy_tips: i32,
    pub enable_cavity_cn: i32,
    pub cavity_margin: f64,
    /// 0 = "all", 1 = "anchored", 2 = "two_copy", 3 = "spanned"
    pub join_policy: i32,
    /// c28, under "spanned" only: F3 X-nodes are repeats, F5 bridge crossings need spanning pairs, F6 skip 0-depth
    pub xnode_span: i32,
    pub bridge_span: i32,
    pub skip_zero_depth: i32,
    /// c38, under "spanned" only: full-graph X-nodes (foreign / unbinned branches count); 1 = crossed only on spanning
    /// pairs scored against every continuation group, 2 = evidence only (refused when the pairs pick a foreign exit)
    pub xnode_full: i32,
    /// W2/W3 (ABI v5), under "spanned" only: oriented total_links on single-copy sub-k bridges + repeat bubble guard
    pub bridge_total_links: i32,
    pub repeat_bubble_guard: i32,
}

/// Shared read-only graph topology & PE CSR for `WalkTracer`.
pub struct WalkGraphView<'a> {
    pub n: usize,
    pub k: i32,
    pub length: &'a [i32],
    pub ptr: &'a [i64],  // [2n + 1] end adjacency CSR
    pub nbr: &'a [i64],  // [2m] sorted neighbour ends per end
    pub pptr: &'a [i64], // [n + 1] node PE CSR
    pub pnbr: &'a [i64], // [2*mp] sorted neighbour nodes per node
    pub pw: &'a [f64],   // [2*mp]
    pub pe_end_keys: Vec<i64>, // sorted `min(a,b)*(2n)+max(a,b)` for end-level PE
    pub pe_end_w: Vec<f64>,
    pub depth: &'a [f64],
    pub dvar: &'a [f64],
    pub window_bp: f64,
    pub tip_max_bp: i32,
    pub br_keys: Vec<i64>, // sorted `min(a,b)*(2n)+max(a,b)` of sub-k overlap bridges (c28 F5)
    pub br_tot: Vec<f64>,  // parallel oriented max(total_links, pe95_total) per sub-k bridge (W2)
    pub rp_trip_keys: Vec<(i64, i64, i64)>, // sorted (r_u, a_end, x) exact read-path triplets (v4.3 C1p)
    pub rp_trip_w: Vec<f64>,
}

/// Single step `(unitig, plus)` packed as `2*u + (0 if plus else 1)`? No: store `(u: i64, plus: bool)` explicitly!
pub type Walk = Vec<(i64, bool)>;

#[inline(always)]
fn leave_end(u: i64, plus: bool) -> i64 {
    if plus { 2 * u + 1 } else { 2 * u }
}

#[inline(always)]
fn enter_end(u: i64, plus: bool) -> i64 {
    if plus { 2 * u } else { 2 * u + 1 }
}

impl<'a> WalkGraphView<'a> {
    #[inline(always)]
    fn raw_nbrs(&self, e: i64) -> &'a [i64] {
        let eu = e as usize;
        &self.nbr[self.ptr[eu] as usize..self.ptr[eu + 1] as usize]
    }

    #[inline(always)]
    fn has_edge(&self, e: i64, target_enter: i64) -> bool {
        let arr = self.raw_nbrs(e);
        arr.binary_search(&target_enter).is_ok()
    }

    #[inline(always)]
    fn is_circ(&self, w: &Walk) -> bool {
        if w.is_empty() {
            return false;
        }
        let last = w[w.len() - 1];
        let first = w[0];
        self.has_edge(leave_end(last.0, last.1), enter_end(first.0, first.1))
    }

    /// Build sorted end-level PE lookup matching `WalkTracer.end_pe` (`lo * (2 * g.n) + hi`, stable sort).
    pub fn build_pe_end_index(n: usize, pe_a: &[i64], pe_b: &[i64], pe_w_sum: &[f64]) -> (Vec<i64>, Vec<f64>) {
        let n2 = (2 * n) as i64;
        let mut pairs: Vec<(i64, f64)> = Vec::with_capacity(pe_a.len());
        for i in 0..pe_a.len() {
            let a = pe_a[i];
            let b = pe_b[i];
            if (a >> 1) != (b >> 1) {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                pairs.push((lo * n2 + hi, pe_w_sum[i]));
            }
        }
        pairs.sort_by_key(|&(k, _)| k); // stable sort matching np.argsort(key, kind="stable")
        let mut keys = Vec::with_capacity(pairs.len());
        let mut w = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            keys.push(k);
            w.push(v);
        }
        (keys, w)
    }

    /// The topology edge between ends x and y is a sub-k overlap bridge (= WalkTracer.is_bridge).
    #[inline]
    fn is_bridge(&self, x: i64, y: i64) -> bool {
        if self.br_keys.is_empty() {
            return false;
        }
        let (lo, hi) = if x < y { (x, y) } else { (y, x) };
        let k = lo * (2 * self.n as i64) + hi;
        let i = self.br_keys.partition_point(|&kv| kv < k);
        i < self.br_keys.len() && self.br_keys[i] == k
    }

    /// Exact read-path triplet lookup `(r_u, a_end, x)` -> weight (`0-ULP` match with walks.py `_grp_score`).
    #[inline]
    fn triplet_weight(&self, r_u: i64, a_end: i64, x: i64) -> Option<f64> {
        if self.rp_trip_keys.is_empty() {
            return None;
        }
        let k = (r_u, a_end, x);
        let i = self.rp_trip_keys.partition_point(|&kv| kv < k);
        if i < self.rp_trip_keys.len() && self.rp_trip_keys[i] == k {
            Some(self.rp_trip_w[i])
        } else {
            None
        }
    }

    #[inline]
    fn grp_triplet_boost(&self, r_u: i64, anc: &[i64], grp: &[i64], base_val: f64) -> f64 {
        let mut val = base_val;
        if !self.rp_trip_keys.is_empty() {
            let n_anc = anc.len().min(2);
            for &a_end in &anc[..n_anc] {
                for &x in grp {
                    if let Some(tw) = self.triplet_weight(r_u, a_end, x) {
                        if tw > val {
                            val = tw;
                        }
                    }
                }
            }
        }
        val
    }

    /// Oriented max(total_links, pe95_total) across sub-k bridge (x, y) (= WalkTracer.bridge_total_links).
    #[inline]
    fn bridge_total_links(&self, x: i64, y: i64) -> f64 {
        if self.br_keys.is_empty() {
            return 0.0;
        }
        let (lo, hi) = if x < y { (x, y) } else { (y, x) };
        let k = lo * (2 * self.n as i64) + hi;
        let i = self.br_keys.partition_point(|&kv| kv < k);
        if i < self.br_keys.len() && self.br_keys[i] == k {
            self.br_tot[i]
        } else {
            0.0
        }
    }

    /// Budget/depth-only repeat test (= WalkTracer.is_multi, WITHOUT xnodes).
    #[inline(always)]
    fn is_depth_or_budget_multi(
        &self,
        v: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        lam: f64,
    ) -> bool {
        let b = u_to_loc.get(&v).map(|&l| budget[l]).unwrap_or(1);
        b >= 2
            || (lam > 0.0
                && self.depth[v as usize] >= 1.5 * lam
                && self.flow_z(v as usize, lam, 1.0) >= 2.5)
    }

    /// Repeat-internal 1-SNP divergence bubble guard (= walks.py is_repeat_bubble).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn is_repeat_bubble(
        &self,
        u_src: i64,
        a0: i64,
        a1: i64,
        sink: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
    ) -> bool {
        if fl.join_policy != 3 || fl.repeat_bubble_guard == 0 || lam <= 0.0 {
            return false;
        }
        if !(self.is_depth_or_budget_multi(u_src, u_to_loc, budget, lam)
            && self.is_depth_or_budget_multi(sink, u_to_loc, budget, lam))
        {
            return false;
        }
        let d0 = self.depth[a0 as usize];
        let d1 = self.depth[a1 as usize];
        d0.min(d1) >= 0.6 * lam && (d0 + d1) >= 1.65 * lam
    }

    #[inline(always)]
    fn end_pe(&self, x: i64, y: i64) -> f64 {
        if self.pe_end_keys.is_empty() {
            return 0.0;
        }
        let (lo, hi) = if x < y { (x, y) } else { (y, x) };
        let k = lo * ((2 * self.n) as i64) + hi;
        let i = self.pe_end_keys.partition_point(|&kv| kv < k);
        if i < self.pe_end_keys.len() && self.pe_end_keys[i] == k {
            self.pe_end_w[i]
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn is_multi(&self, v: i64, u_to_loc: &HashMap<i64, usize>, budget: &[i32], lam: f64, xn: &[bool]) -> bool {
        let loc = u_to_loc.get(&v).copied();
        let b = loc.map(|l| budget[l]).unwrap_or(1);
        b >= 2
            || (lam > 0.0
                && self.depth[v as usize] >= 1.5 * lam
                && self.flow_z(v as usize, lam, 1.0) >= 2.5)
            || loc.map(|l| xn.get(l).copied().unwrap_or(false)).unwrap_or(false)
    }

    #[inline]
    fn span_pe(&self, anchors: &[i64], x: i64, u_to_loc: &HashMap<i64, usize>, reach: f64) -> f64 {
        if anchors.is_empty() {
            return 0.0;
        }
        let mut far: Vec<i64> = Vec::with_capacity(8);
        far.push(x);
        if (self.length[(x >> 1) as usize] as f64) < reach {
            for &y in self.raw_nbrs(x ^ 1) {
                if u_to_loc.contains_key(&(y >> 1)) {
                    far.push(y);
                }
            }
        }
        let mut acc = 0.0;
        for &a in anchors {
            for &y in &far {
                acc += self.end_pe(a, y);
            }
        }
        acc
    }

    /// span_pe with every successor of a short exit counted, in-bin or not (c38 full-graph X-node gate).
    #[inline]
    fn span_pe_all(&self, anchors: &[i64], x: i64, reach: f64) -> f64 {
        if anchors.is_empty() {
            return 0.0;
        }
        let mut far: Vec<i64> = Vec::with_capacity(8);
        far.push(x);
        if (self.length[(x >> 1) as usize] as f64) < reach {
            for &y in self.raw_nbrs(x ^ 1) {
                far.push(y);
            }
        }
        let mut acc = 0.0;
        for &a in anchors {
            for &y in &far {
                acc += self.end_pe(a, y);
            }
        }
        acc
    }

    /// Sequencing-error stub or low-depth intra-bin error loop (= walks.py err_stub):
    /// < 2k bp, depth <= max(1.5, flow_lo x d_ref), and far end either dead-end or strictly inside this bin.
    #[inline]
    fn err_stub(&self, x: i64, d_ref: f64, fl: &WalkTraceFlags, u_to_loc: &HashMap<i64, usize>) -> bool {
        let v = (x >> 1) as usize;
        if !(self.length[v] < 2 * self.k && self.depth[v] <= f64::max(1.5, fl.flow_lo * d_ref)) {
            return false;
        }
        let far = self.raw_nbrs(x ^ 1);
        far.is_empty() || far.iter().all(|&y| u_to_loc.contains_key(&(y >> 1)))
    }

    /// Full-graph continuation groups of end e (= walks.py full_groups): error stubs/loops dropped, a reconverging
    /// 2-arm bubble is one group.
    fn full_groups(
        &self,
        e: i64,
        fl: &WalkTraceFlags,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        lam: f64,
    ) -> Vec<Vec<i64>> {
        let d_e = self.depth[(e >> 1) as usize];
        let t_vec: Vec<i64> = self.raw_nbrs(e).iter().copied().filter(|&x| !self.err_stub(x, d_e, fl, u_to_loc)).collect();
        if t_vec.len() == 2 && (t_vec[0] >> 1) != (t_vec[1] >> 1) {
            let d0 = self.depth[(t_vec[0] >> 1) as usize];
            let d1 = self.depth[(t_vec[1] >> 1) as usize];
            let o0: HashSet<i64> = self
                .raw_nbrs(t_vec[0] ^ 1)
                .iter()
                .copied()
                .filter(|&y| !self.err_stub(y, d0, fl, u_to_loc))
                .map(|y| y >> 1)
                .collect();
            let o1: HashSet<i64> = self
                .raw_nbrs(t_vec[1] ^ 1)
                .iter()
                .copied()
                .filter(|&y| !self.err_stub(y, d1, fl, u_to_loc))
                .map(|y| y >> 1)
                .collect();
            let sink_ok = if o0.len() == 1 && o0 == o1 && !o0.contains(&(e >> 1)) {
                let sink = *o0.iter().next().unwrap();
                !self.is_repeat_bubble(e >> 1, t_vec[0] >> 1, t_vec[1] >> 1, sink, u_to_loc, budget, lam, fl)
            } else {
                false
            };
            if sink_ok
                || self.has_edge(t_vec[0] ^ 1, t_vec[1])
                || self.has_edge(t_vec[1] ^ 1, t_vec[0])
            {
                return vec![t_vec];
            }
        }
        t_vec.into_iter().map(|x| vec![x]).collect()
    }

    /// c38: xn holds the multi flags at [0, mu) and the full-graph X-node flags at [mu, 2 mu) (mu = u_to_loc.len()).
    #[inline(always)]
    fn is_xfull(&self, v: i64, u_to_loc: &HashMap<i64, usize>, xn: &[bool]) -> bool {
        let mu = u_to_loc.len();
        if xn.len() <= mu {
            return false;
        }
        u_to_loc.get(&v).map(|&l| xn[mu + l]).unwrap_or(false)
    }

    fn exit_groups(
        &self,
        e: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
    ) -> Vec<Vec<i64>> {
        let legacy_tips = fl.legacy_tips != 0;
        let mut t_vec: Vec<i64> = self
            .raw_nbrs(e)
            .iter()
            .copied()
            .filter(|&x| {
                u_to_loc.contains_key(&(x >> 1))
                    && !self.is_micro_tip(x, u_to_loc, budget, used, legacy_tips)
                    && !self.is_med_deadend_tip(x)
            })
            .collect();
        if fl.enable_flow_prune != 0 && t_vec.len() > 1 && lam > 0.0 {
            let dmax = t_vec
                .iter()
                .map(|&x| self.depth[(x >> 1) as usize])
                .fold(f64::NEG_INFINITY, f64::max);
            let keep: Vec<i64> = t_vec
                .iter()
                .copied()
                .filter(|&x| {
                    let v = (x >> 1) as usize;
                    !(self.depth[v] <= fl.flow_lo * dmax
                        && self.length[v] <= fl.flow_max_bp
                        && self.flow_z(v, lam, 1.0) <= fl.flow_zmax)
                })
                .collect();
            if !keep.is_empty() {
                t_vec = keep;
            }
        }
        if t_vec.len() == 2 && (t_vec[0] >> 1) != (t_vec[1] >> 1) {
            let o0: HashSet<i64> = self
                .raw_nbrs(t_vec[0] ^ 1)
                .iter()
                .map(|&y| y >> 1)
                .filter(|v| u_to_loc.contains_key(v))
                .collect();
            let o1: HashSet<i64> = self
                .raw_nbrs(t_vec[1] ^ 1)
                .iter()
                .map(|&y| y >> 1)
                .filter(|v| u_to_loc.contains_key(v))
                .collect();
            let sink_ok = if o0.len() == 1 && o0 == o1 && !o0.contains(&(e >> 1)) {
                let sink = *o0.iter().next().unwrap();
                !self.is_repeat_bubble(e >> 1, t_vec[0] >> 1, t_vec[1] >> 1, sink, u_to_loc, budget, lam, fl)
            } else {
                false
            };
            if sink_ok
                || self.has_edge(t_vec[0] ^ 1, t_vec[1])
                || self.has_edge(t_vec[1] ^ 1, t_vec[0])
            {
                return vec![t_vec];
            }
        }
        t_vec.into_iter().map(|x| vec![x]).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_entered(
        &self,
        walk: &Walk,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
        xn: &[bool],
    ) -> bool {
        let mut i = walk.len() as isize - 1;
        while i >= 0 && self.is_multi(walk[i as usize].0, u_to_loc, budget, lam, xn) {
            i -= 1;
        }
        if i >= 0 && ((i as usize) + 1) < walk.len() {
            let nxt = walk[(i as usize) + 1];
            self.exit_groups(enter_end(nxt.0, nxt.1), u_to_loc, budget, used, lam, fl).len() >= 2
        } else {
            false
        }
    }

    fn walk_anchors(
        &self,
        walk: &Walk,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        lam: f64,
        xn: &[bool],
    ) -> Vec<i64> {
        let reach = self.window_bp;
        let k1 = (self.k - 1) as i64;
        let mut out = Vec::new();
        let mut acc = 0i64;
        for &(wu, pl) in walk.iter().rev() {
            if (acc as f64) >= reach {
                break;
            }
            if !self.is_multi(wu, u_to_loc, budget, lam, xn) {
                out.push(leave_end(wu, pl));
            }
            acc += (self.length[wu as usize] as i64) - k1;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn repeat_gate(
        &self,
        walk: &Walk,
        e: i64,
        cands: &[i64],
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
        spanned_exit: &mut HashMap<i64, HashSet<i64>>,
        stats: &mut WalkStatsC,
        xn: &[bool],
    ) -> Option<Vec<i64>> {
        let groups = self.exit_groups(e, u_to_loc, budget, used, lam, fl);
        let mut xf = self.is_xfull(e >> 1, u_to_loc, xn);
        let reach = self.window_bp;
        if xf && fl.xnode_full == 2 {
            // evidence-only (= walks.py xnode_full 2): veto when spanning pairs pick an exit the walk cannot take
            let anc = self.walk_anchors(walk, u_to_loc, budget, lam, xn);
            let gf = self.full_groups(e, fl, u_to_loc, budget, lam);
            let mut sf: Vec<(f64, usize)> = gf
                .iter()
                .enumerate()
                .map(|(i, grp)| {
                    let s: f64 = grp.iter().map(|&x| self.span_pe_all(&anc, x, reach)).sum();
                    (self.grp_triplet_boost(e >> 1, &anc, grp, s), i)
                })
                .collect();
            sf.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
            let f1 = sf[0].0;
            let f2 = if sf.len() > 1 { sf[1].0 } else { 0.0 };
            if f1 >= fl.min_pe && f1 >= fl.ratio * f2.max(0.5) && !cands.iter().any(|x| gf[sf[0].1].contains(x)) {
                stats.stop_xnode_foreign += 1;
                return Some(Vec::new());
            }
            xf = false;
        }
        let needs_gate = xf
            || groups.len() >= 2
            || (!groups.is_empty()
                && self.merge_entered(walk, u_to_loc, budget, used, lam, fl, xn)
                && groups[0].iter().any(|&x| !self.is_multi(x >> 1, u_to_loc, budget, lam, xn)));
        if !needs_gate {
            return None;
        }
        let anc = self.walk_anchors(walk, u_to_loc, budget, lam, xn);
        // c38: a full-graph X-node is scored against all its continuation groups (= walks.py GS)
        let gs_full: Vec<Vec<i64>> = if xf { self.full_groups(e, fl, u_to_loc, budget, lam) } else { Vec::new() };
        let gs: &Vec<Vec<i64>> = if xf { &gs_full } else { &groups };
        let mut sc: Vec<(f64, usize)> = gs
            .iter()
            .enumerate()
            .map(|(i, grp)| {
                let s: f64 = grp
                    .iter()
                    .map(|&x| if xf { self.span_pe_all(&anc, x, reach) } else { self.span_pe(&anc, x, u_to_loc, reach) })
                    .sum();
                (self.grp_triplet_boost(e >> 1, &anc, grp, s), i)
            })
            .collect();
        sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        let s1 = sc[0].0;
        let s2 = if sc.len() > 1 { sc[1].0 } else { 0.0 };
        if s1 >= fl.min_pe && s1 >= fl.ratio * s2.max(0.5) {
            let win_grp = &gs[sc[0].1];
            let keep: Vec<i64> = cands.iter().copied().filter(|x| win_grp.contains(x)).collect();
            if keep.is_empty() {
                if xf {
                    stats.stop_xnode_foreign += 1;
                } else {
                    stats.stop_repeat_used += 1;
                }
            } else {
                if xf {
                    stats.xnode_spanned += 1;
                } else {
                    stats.repeat_spanned += 1;
                }
                spanned_exit.entry(e).or_default().extend(win_grp.iter().copied());
                let mut i = walk.len() as isize - 1;
                while i >= 0 && self.is_multi(walk[i as usize].0, u_to_loc, budget, lam, xn) {
                    i -= 1;
                }
                if i >= 0 && ((i as usize) + 1) < walk.len() {
                    let tail0 = walk[(i as usize) + 1];
                    let prev = walk[i as usize];
                    spanned_exit
                        .entry(enter_end(tail0.0, tail0.1))
                        .or_default()
                        .insert(leave_end(prev.0, prev.1));
                }
            }
            return Some(keep);
        }
        if let Some(taken) = spanned_exit.get(&e) {
            let b_e = u_to_loc.get(&(e >> 1)).map(|&loc| budget[loc]).unwrap_or(1);
            if b_e == 2 && groups.len() == 2 && !taken.is_empty() {
                let free: Vec<&Vec<i64>> = groups
                    .iter()
                    .filter(|grp| !grp.iter().any(|x| taken.contains(x)))
                    .collect();
                let mut contrary = 0.0f64;
                for &(sv, idx) in &sc {
                    if gs[idx].iter().any(|x| taken.contains(x)) && sv > contrary {
                        contrary = sv;
                    }
                }
                if free.len() == 1
                    && cands.iter().any(|x| free[0].contains(x))
                    && contrary < fl.min_pe
                {
                    stats.repeat_forced += 1;
                    let keep: Vec<i64> = cands.iter().copied().filter(|x| free[0].contains(x)).collect();
                    return Some(keep);
                }
            }
        }
        if xf {
            stats.stop_xnode_unspanned += 1;
        } else {
            stats.stop_repeat_unspanned += 1;
        }
        Some(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn forced_exit(
        &self,
        e: i64,
        x: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
        spanned_exit: &HashMap<i64, HashSet<i64>>,
        xn: &[bool],
    ) -> bool {
        let Some(taken) = spanned_exit.get(&e) else {
            return false;
        };
        if taken.is_empty() {
            return false;
        }
        let b_e = u_to_loc.get(&(e >> 1)).map(|&loc| budget[loc]).unwrap_or(1);
        if b_e != 2 || !self.is_multi(e >> 1, u_to_loc, budget, lam, xn) {
            return false;
        }
        let groups = self.exit_groups(e, u_to_loc, budget, used, lam, fl);
        if groups.len() != 2 {
            return false;
        }
        let free: Vec<&Vec<i64>> = groups
            .iter()
            .filter(|grp| !grp.iter().any(|y| taken.contains(y)))
            .collect();
        free.len() == 1 && free[0].contains(&x)
    }

    #[inline(always)]
    fn flow_z(&self, v: usize, lam: f64, copies: f64) -> f64 {
        let d = self.depth[v];
        let sd = 0.18 * copies * lam;
        (d - copies * lam) / (self.dvar[v] + sd * sd + 1e-9).sqrt()
    }

    #[inline(always)]
    fn cavity_copies(&self, v: usize, lam: f64, other: f64, other_var: f64) -> (i32, f64) {
        let mu = self.depth[v] - other;
        let var0 = self.dvar[v] + other_var;
        let mut best_c = 1i32;
        let mut best_ll = f64::NEG_INFINITY;
        let mut second_ll = f64::NEG_INFINITY;
        for c in 1..=8i32 {
            let cf = c as f64;
            let sd = 0.18 * cf * lam;
            let var = var0 + sd * sd + 1e-9;
            let diff = mu - cf * lam;
            let ll = -0.5 * diff * diff / var - 0.5 * var.ln();
            if ll > best_ll {
                second_ll = best_ll;
                best_ll = ll;
                best_c = c;
            } else if ll > second_ll {
                second_ll = ll;
            }
        }
        (best_c, best_ll - second_ll)
    }

    /// Sum of PE links from node `v` to any node in `window` (exact match with Python `sum(pv.get(u, 0.0) for u in window)`).
    /// Note: in `walks.py`, `self.pe(v)` builds `dict(zip(pnbr, pw))` — if duplicate keys existed in `pnbr`,
    /// Python dict keeps the last one; since `pe_a, pe_b` is per end-pair, two different end-pairs between the
    /// same `(u, v)` can create multiple rows in `pnbr` for the same `u`, and Python's `dict(zip(...))` keeps the LAST!
    #[inline]
    fn pe_lookup_last(&self, v: usize, target: i64) -> f64 {
        let s = self.pptr[v] as usize;
        let e = self.pptr[v + 1] as usize;
        let sl = &self.pnbr[s..e];
        // `pnbr` is sorted ascending; find last occurrence of `target`
        let pos = sl.partition_point(|&x| x <= target);
        if pos > 0 && sl[pos - 1] == target {
            self.pw[s + pos - 1]
        } else {
            0.0
        }
    }

    #[inline]
    fn support_window(&self, window: &[i64], v: usize) -> f64 {
        let mut acc = 0.0;
        for &u in window {
            acc += self.pe_lookup_last(v, u);
        }
        acc
    }

    fn window_of(&self, w: &Walk, from_right: bool) -> Vec<i64> {
        let mut out = Vec::new();
        let mut acc = 0i64;
        let lim = self.window_bp + 2.0 * (self.k as f64);
        if from_right {
            for &(u, _) in w.iter().rev() {
                out.push(u);
                acc += self.length[u as usize] as i64;
                if (acc as f64) >= lim {
                    break;
                }
            }
        } else {
            for &(u, _) in w.iter() {
                out.push(u);
                acc += self.length[u as usize] as i64;
                if (acc as f64) >= lim {
                    break;
                }
            }
        }
        out
    }

    /// Exact port of `WalkTracer.trace(...)` for one polymer (zero Python dict/set overhead!).
    pub fn trace_one(
        &self,
        nodes: &[i64],
        copies: &[i64],
        other_flow: Option<&[f64]>,
        fl: &WalkTraceFlags,
        stats: &mut WalkStatsC,
    ) -> Vec<Walk> {
        let m = nodes.len();
        if m == 0 {
            return Vec::new();
        }
        // Dense local index per bin (node_u -> local idx 0..m_uniq)
        // Handles any duplicate nodes identically to Python dict comprehension `{u: max(1, c)}`
        let mut u_to_loc: HashMap<i64, usize> = HashMap::with_capacity(m * 2);
        let mut uniq_u: Vec<i64> = Vec::with_capacity(m);
        let mut budget: Vec<i32> = Vec::with_capacity(m);
        let mut oth_vec: Vec<f64> = Vec::with_capacity(m);

        for i in 0..m {
            let u = nodes[i];
            let cp = copies[i].max(1) as i32;
            let ov = other_flow.map(|arr| arr[i]).unwrap_or(0.0);
            if let Some(&loc) = u_to_loc.get(&u) {
                budget[loc] = cp;
                oth_vec[loc] = ov;
            } else {
                let loc = uniq_u.len();
                u_to_loc.insert(u, loc);
                uniq_u.push(u);
                budget.push(cp);
                oth_vec.push(ov);
            }
        }
        let mu = uniq_u.len();

        // Polymer flow scale lam (median depth of long >=1000 unitigs, else all)
        let mut ref_d: Vec<f64> = Vec::with_capacity(mu);
        for &u in &uniq_u {
            if self.length[u as usize] >= 1000 {
                ref_d.push(self.depth[u as usize]);
            }
        }
        if ref_d.len() < 3 {
            ref_d.clear();
            for &u in &uniq_u {
                ref_d.push(self.depth[u as usize]);
            }
        }
        let lam = if ref_d.is_empty() {
            0.0
        } else {
            ref_d.sort_by(|a, b| a.total_cmp(b));
            let mid = ref_d.len() / 2;
            if ref_d.len() % 2 == 1 {
                ref_d[mid]
            } else {
                0.5 * (ref_d[mid - 1] + ref_d[mid])
            }
        };

        // c28 F6: zero-depth unitigs leave the walk budget (= walks.py skip_zero_depth; lam is taken before)
        let mut m_eff = m;
        if fl.join_policy == 3 && fl.skip_zero_depth != 0 {
            let n_live = nodes.iter().filter(|&&u| self.depth[u as usize] > 0.0).count();
            if n_live < m {
                stats.skip_zero_depth += (m - n_live) as i64;
                m_eff = n_live;
                let mut nu: HashMap<i64, usize> = HashMap::with_capacity(n_live * 2);
                let mut nuq: Vec<i64> = Vec::with_capacity(n_live);
                let mut nb: Vec<i32> = Vec::with_capacity(n_live);
                let mut no: Vec<f64> = Vec::with_capacity(n_live);
                for loc in 0..uniq_u.len() {
                    let u = uniq_u[loc];
                    if self.depth[u as usize] > 0.0 {
                        nu.insert(u, nuq.len());
                        nuq.push(u);
                        nb.push(budget[loc]);
                        no.push(oth_vec[loc]);
                    }
                }
                u_to_loc = nu;
                uniq_u = nuq;
                budget = nb;
                oth_vec = no;
            }
        }
        let mu = uniq_u.len();

        // Repeat copy budget raising (exact cavity MAP or legacy ratio)
        if fl.enable_repeat_budget != 0 && fl.enable_cavity_cn != 0 && m_eff >= 5 && lam > 0.5 {
            for loc in 0..mu {
                let u = uniq_u[loc];
                if self.length[u as usize] >= 15_000 {
                    continue;
                }
                let d0 = self
                    .raw_nbrs(2 * u)
                    .iter()
                    .filter(|&&x| u_to_loc.contains_key(&(x >> 1)))
                    .count();
                let d1 = self
                    .raw_nbrs(2 * u + 1)
                    .iter()
                    .filter(|&&x| u_to_loc.contains_key(&(x >> 1)))
                    .count();
                if d0.max(d1) < 2 || d0.min(d1) < 1 {
                    continue;
                }
                let o = oth_vec[loc];
                let (c_hat, margin) = self.cavity_copies(u as usize, lam, o, (0.18 * o) * (0.18 * o));
                if c_hat > budget[loc] && margin >= fl.cavity_margin {
                    budget[loc] = c_hat;
                    stats.cavity_cn_raised += 1;
                }
            }
        } else if fl.enable_repeat_budget != 0 && m_eff >= 5 && lam > 0.5 {
            for loc in 0..mu {
                let u = uniq_u[loc];
                if self.length[u as usize] >= 15_000 {
                    continue;
                }
                let du = self.depth[u as usize];
                if du >= 1.65 * lam {
                    let d0 = self
                        .raw_nbrs(2 * u)
                        .iter()
                        .filter(|&&x| u_to_loc.contains_key(&(x >> 1)))
                        .count();
                    let d1 = self
                        .raw_nbrs(2 * u + 1)
                        .iter()
                        .filter(|&&x| u_to_loc.contains_key(&(x >> 1)))
                        .count();
                    if d0.max(d1) >= 2 && d0.min(d1) >= 1 {
                        let est = ((du / lam).round_ties_even() as i32).min(8);
                        if est > budget[loc] {
                            budget[loc] = est;
                        }
                    }
                }
            }
        }

        let mut used = vec![0i32; mu];
        let span = fl.join_policy == 3;
        let mut spanned_exit: HashMap<i64, HashSet<i64>> = HashMap::new();

        // c28 F3: in-bin X-nodes (>= 2 exit groups on both ends) are repeats by topology (= walks.py xnodes)
        let mut xn: Vec<bool> = Vec::new();
        if span && fl.xnode_span != 0 {
            xn = vec![false; mu];
            let mut nx = 0i64;
            for loc in 0..mu {
                let u = uniq_u[loc];
                if self.exit_groups(2 * u, &u_to_loc, &budget, &used, lam, fl).len() >= 2
                    && self.exit_groups(2 * u + 1, &u_to_loc, &budget, &used, lam, fl).len() >= 2
                {
                    xn[loc] = true;
                    nx += 1;
                }
            }
            stats.xnodes += nx;
        }
        // c38 full-graph X-nodes (= walks.py xfull, also multi): flags at xn[mu + loc]
        if span && fl.xnode_full != 0 {
            if xn.is_empty() {
                xn = vec![false; mu];
            }
            xn.resize(2 * mu, false);
            let mut nf = 0i64;
            for loc in 0..mu {
                let u = uniq_u[loc];
                if self.full_groups(2 * u, fl, &u_to_loc, &budget, lam).len() >= 2 && self.full_groups(2 * u + 1, fl, &u_to_loc, &budget, lam).len() >= 2 {
                    xn[loc] = true;
                    xn[mu + loc] = true;
                    nf += 1;
                }
            }
            stats.xnodes_full += nf;
        }

        // Seed order: under "spanned", single-copy seeds first; then decreasing length, tie-break ascending u
        let mut order: Vec<usize> = (0..mu).collect();
        order.sort_by(|&a, &b| {
            let ua = uniq_u[a];
            let ub = uniq_u[b];
            let ma = span && self.is_multi(ua, &u_to_loc, &budget, lam, &xn);
            let mb = span && self.is_multi(ub, &u_to_loc, &budget, lam, &xn);
            ma.cmp(&mb)
                .then(self.length[ub as usize].cmp(&self.length[ua as usize]))
                .then(ua.cmp(&ub))
        });

        let mut walks: Vec<Walk> = Vec::new();
        for &s_loc in &order {
            if used[s_loc] > 0 {
                continue;
            }
            used[s_loc] += 1;
            let mut w: Walk = vec![(uniq_u[s_loc], true)];
            let closed = self.extend_walk(&mut w, &u_to_loc, &budget, &mut used, lam, fl, &mut spanned_exit, stats, &xn);
            if !closed {
                let mut rw: Walk = w.iter().rev().map(|&(u, p)| (u, !p)).collect();
                self.extend_walk(&mut rw, &u_to_loc, &budget, &mut used, lam, fl, &mut spanned_exit, stats, &xn);
                w = rw.iter().rev().map(|&(u, p)| (u, !p)).collect();
            }
            walks.push(w);
        }

        // "spanned": drop short (<= 2500 bp) non-circular walks containing zero single-copy unitigs
        if span && walks.len() > 1 {
            let k1 = (self.k - 1) as i64;
            let mut keep: Vec<Walk> = Vec::with_capacity(walks.len());
            for w in &walks {
                let sum_l: i64 = w.iter().map(|&(u, _)| self.length[u as usize] as i64).sum();
                let bp = sum_l - k1 * ((w.len() as i64) - 1);
                if bp <= 2500
                    && w.iter().all(|&(u, _)| self.is_multi(u, &u_to_loc, &budget, lam, &xn))
                    && !self.is_circ(w)
                {
                    stats.drop_repeat_copy += 1;
                    continue;
                }
                keep.push(w.clone());
            }
            if !keep.is_empty() {
                walks = keep;
            }
        }

        if fl.enable_redundant_drop != 0 && walks.len() > 1 {
            walks = self.drop_redundant(walks, &u_to_loc, lam, stats);
        }
        if fl.enable_join != 0 && !walks.is_empty() && (walks.len() > 1 || !self.is_circ(&walks[0])) {
            walks = self.join_walks(walks, &u_to_loc, &budget, &used, lam, fl, &spanned_exit, stats, &xn);
        }
        walks
    }

    fn cands_of(&self, e: i64, u_to_loc: &HashMap<i64, usize>, budget: &[i32], used: &[i32]) -> Vec<i64> {
        let mut out = Vec::new();
        for &x in self.raw_nbrs(e) {
            let v = x >> 1;
            if let Some(&loc) = u_to_loc.get(&v) {
                if used[loc] < budget[loc] {
                    out.push(x);
                }
            }
        }
        out
    }

    fn is_micro_tip(
        &self,
        x: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        legacy_tips: bool,
    ) -> bool {
        let v = (x >> 1) as usize;
        if self.length[v] >= self.tip_max_bp {
            return false;
        }
        if legacy_tips {
            return self.cands_of(x ^ 1, u_to_loc, budget, used).is_empty();
        }
        !self.raw_nbrs(x ^ 1).iter().any(|&y| u_to_loc.contains_key(&(y >> 1)))
    }

    fn is_med_deadend_tip(&self, x: i64) -> bool {
        let v = (x >> 1) as usize;
        self.length[v] < 1500 && self.raw_nbrs(x ^ 1).is_empty()
    }

    fn is_closed_node(&self, u: i64, u_to_loc: &HashMap<i64, usize>, allowed: &HashSet<i64>) -> bool {
        for side in 0..2 {
            for &nx in self.raw_nbrs(2 * u + side) {
                let nv = nx >> 1;
                if u_to_loc.contains_key(&nv) && !allowed.contains(&nv) {
                    return false;
                }
            }
        }
        true
    }

    fn pop_superbubble(
        &self,
        cands: &[i64],
        parent_u: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
    ) -> Option<(Vec<i64>, Vec<i64>)> {
        const MAX_HOPS: usize = 6;
        const MAX_BP: i32 = 2500;
        if cands.len() < 2 || cands.len() > 4 {
            return None;
        }
        let mut branch_paths: Vec<HashMap<i64, Vec<i64>>> = Vec::with_capacity(cands.len());
        for &x0 in cands {
            let v0 = x0 >> 1;
            let l0 = self.length[v0 as usize];
            if l0 > MAX_BP {
                return None;
            }
            let mut paths: HashMap<i64, Vec<i64>> = HashMap::new();
            let mut q: VecDeque<(i64, Vec<i64>, i32)> = VecDeque::new();
            q.push_back((x0, vec![x0], l0));
            let mut vis_u: HashSet<i64> = HashSet::new();
            vis_u.insert(v0);
            while let Some((cur, pth, bp)) = q.pop_front() {
                if vis_u.len() > 24 {
                    break;
                }
                if pth.len() >= MAX_HOPS {
                    continue;
                }
                for &nx in self.raw_nbrs(cur ^ 1) {
                    let nv = nx >> 1;
                    let Some(&nv_loc) = u_to_loc.get(&nv) else {
                        continue;
                    };
                    if !paths.contains_key(&nx) && !pth.iter().any(|&e| (e >> 1) == nv) {
                        paths.insert(nx, pth.clone());
                        let nbp = bp + self.length[nv as usize];
                        if pth.len() + 1 < MAX_HOPS && nbp <= MAX_BP && used[nv_loc] < budget[nv_loc] {
                            vis_u.insert(nv);
                            let mut npth = pth.clone();
                            npth.push(nx);
                            q.push_back((nx, npth, nbp));
                        }
                    }
                }
            }
            branch_paths.push(paths);
        }

        // Common convergence target `t`
        let mut common_list: Vec<i64> = Vec::new();
        for &t in branch_paths[0].keys() {
            let tu = t >> 1;
            let Some(&tloc) = u_to_loc.get(&tu) else {
                continue;
            };
            if used[tloc] >= budget[tloc] {
                continue;
            }
            if branch_paths[1..].iter().all(|m| m.contains_key(&t)) {
                common_list.push(t);
            }
        }
        if common_list.is_empty() {
            return None;
        }
        let best_t = *common_list
            .iter()
            .min_by_key(|&&tt| {
                let max_len = branch_paths.iter().map(|m| m[&tt].len()).max().unwrap_or(0);
                let tot_bp: i64 = branch_paths
                    .iter()
                    .map(|m| m[&tt].iter().map(|&e| self.length[(e >> 1) as usize] as i64).sum::<i64>())
                    .sum();
                (max_len, tot_bp, tt)
            })
            .unwrap();

        let t_u = best_t >> 1;
        let cand_paths: Vec<&Vec<i64>> = branch_paths.iter().map(|m| &m[&best_t]).collect();

        let p_score = |pth: &[i64]| -> (f64, f64, i64, Vec<i64>) {
            let mut min_d = f64::INFINITY;
            let mut sum_dw = 0.0f64;
            let mut sum_w = 0.0f64;
            for &e in pth {
                let u = (e >> 1) as usize;
                let d = self.depth[u];
                let w = (self.length[u].max(1)) as f64;
                if d < min_d {
                    min_d = d;
                }
                sum_dw += d * w;
                sum_w += w;
            }
            let neg_e: Vec<i64> = pth.iter().map(|&e| -e).collect();
            (min_d, sum_dw / sum_w, -(pth.len() as i64), neg_e)
        };

        let mut best_i = 0usize;
        let mut best_sc = p_score(cand_paths[0]);
        for i in 1..cand_paths.len() {
            let sc = p_score(cand_paths[i]);
            let ord = sc
                .0
                .total_cmp(&best_sc.0)
                .then(sc.1.total_cmp(&best_sc.1))
                .then(sc.2.cmp(&best_sc.2))
                .then(sc.3.cmp(&best_sc.3));
            if ord == std::cmp::Ordering::Greater {
                best_sc = sc;
                best_i = i;
            }
        }

        let best_pth = cand_paths[best_i].clone();
        let best_u: HashSet<i64> = best_pth.iter().map(|&e| e >> 1).collect();
        let mut lose_u: HashSet<i64> = HashSet::new();
        for (i, pth) in cand_paths.iter().enumerate() {
            if i == best_i {
                continue;
            }
            for &e in pth.iter() {
                let eu = e >> 1;
                if !best_u.contains(&eu) && eu != t_u {
                    lose_u.insert(eu);
                }
            }
        }
        let mut allowed: HashSet<i64> = best_u.union(&lose_u).copied().collect();
        allowed.insert(t_u);
        allowed.insert(parent_u);

        let mut lose_sorted: Vec<i64> = lose_u.into_iter().collect();
        lose_sorted.sort_unstable();
        let consume: Vec<i64> = lose_sorted
            .into_iter()
            .filter(|&u| self.length[u as usize] <= MAX_BP && self.is_closed_node(u, u_to_loc, &allowed))
            .collect();
        Some((best_pth, consume))
    }

    /// c28 F5 (= walks.py bridge_spanned): x continues leaving end e over a GFA edge, or over a sub-k bridge that
    /// read pairs span from the walk's single-copy anchors (>= min_pe).
    #[allow(clippy::too_many_arguments)]
    fn bridge_spanned(
        &self,
        walk: &Walk,
        e: i64,
        x: i64,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
        stats: &mut WalkStatsC,
        xn: &[bool],
    ) -> bool {
        if !self.is_bridge(e, x) {
            return true;
        }
        let anc = self.walk_anchors(walk, u_to_loc, budget, lam, xn);
        if self.span_pe(&anc, x, u_to_loc, self.window_bp) >= fl.min_pe {
            return true;
        }
        if fl.bridge_total_links != 0
            && !self.is_multi(e >> 1, u_to_loc, budget, lam, xn)
            && !self.is_multi(x >> 1, u_to_loc, budget, lam, xn)
            && self.bridge_total_links(e, x) >= fl.min_pe
        {
            return true;
        }
        stats.stop_bridge_unspanned += 1;
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn extend_walk(
        &self,
        walk: &mut Walk,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &mut [i32],
        lam: f64,
        fl: &WalkTraceFlags,
        spanned_exit: &mut HashMap<i64, HashSet<i64>>,
        stats: &mut WalkStatsC,
        xn: &[bool],
    ) -> bool {
        let start_enter = enter_end(walk[0].0, walk[0].1);
        let max_steps = fl.max_steps as usize;
        let legacy_tips = fl.legacy_tips != 0;
        let span = fl.join_policy == 3;
        let bspan = span && fl.bridge_span != 0;

        for _ in 0..max_steps {
            let (u, plus) = walk[walk.len() - 1];
            let e = leave_end(u, plus);
            let mut pre: Option<Vec<i64>> = None;
            if self.has_edge(e, start_enter) {
                if span && self.is_multi(u, u_to_loc, budget, lam, xn) {
                    let mut c_plus = self.cands_of(e, u_to_loc, budget, used);
                    c_plus.push(start_enter);
                    pre = self.repeat_gate(walk, e, &c_plus, u_to_loc, budget, used, lam, fl, spanned_exit, stats, xn);
                }
                if pre.as_ref().map(|v| v.contains(&start_enter)).unwrap_or(true) {
                    if bspan && !self.bridge_spanned(walk, e, start_enter, u_to_loc, budget, lam, fl, stats, xn) {
                        return false;
                    }
                    stats.stop_circular += 1;
                    return true;
                }
                if pre.as_ref().map(|v| v.is_empty()).unwrap_or(false) {
                    return false;
                }
            }
            let mut cands = self.cands_of(e, u_to_loc, budget, used);
            if cands.is_empty() {
                let allc = self.raw_nbrs(e);
                if allc.is_empty() {
                    stats.stop_deadend_graph += 1;
                } else if allc.iter().any(|&x| u_to_loc.contains_key(&(x >> 1))) {
                    stats.stop_budget_exhausted += 1;
                } else {
                    stats.stop_no_inbin_nbr += 1;
                }
                return false;
            }

            // 1) Strip micro-tips first
            if cands.len() > 1 {
                let non_mt: Vec<i64> = cands
                    .iter()
                    .copied()
                    .filter(|&x| !self.is_micro_tip(x, u_to_loc, budget, used, legacy_tips))
                    .collect();
                if !non_mt.is_empty() && non_mt.len() < cands.len() {
                    for &x in &cands {
                        if !non_mt.contains(&x) {
                            let loc = u_to_loc[&(x >> 1)];
                            used[loc] = budget[loc];
                        }
                    }
                    stats.bypass_tip += 1;
                    cands = non_mt;
                }
            }

            // 1b) Cavity flow pruning
            if fl.enable_flow_prune != 0 && cands.len() > 1 && lam > 0.0 {
                let dmax = cands
                    .iter()
                    .map(|&x| self.depth[(x >> 1) as usize])
                    .fold(f64::NEG_INFINITY, f64::max);
                let keep: Vec<i64> = cands
                    .iter()
                    .copied()
                    .filter(|&x| {
                        let v = (x >> 1) as usize;
                        !(self.depth[v] <= fl.flow_lo * dmax
                            && self.length[v] <= fl.flow_max_bp
                            && self.flow_z(v, lam, 1.0) <= fl.flow_zmax)
                    })
                    .collect();
                if !keep.is_empty() && keep.len() < cands.len() {
                    stats.flow_prune += (cands.len() - keep.len()) as i64;
                    cands = keep;
                }
            }

            // 1c) Repeat crossing gate ("spanned")
            if span && self.is_multi(u, u_to_loc, budget, lam, xn) {
                let keep = if let Some(ref pre_v) = pre {
                    Some(cands.iter().copied().filter(|x| pre_v.contains(x)).collect::<Vec<i64>>())
                } else {
                    self.repeat_gate(walk, e, &cands, u_to_loc, budget, used, lam, fl, spanned_exit, stats, xn)
                };
                if let Some(kv) = keep {
                    if kv.is_empty() {
                        return false;
                    }
                    cands = kv;
                }
            }

            // 1d) c28 F5: a step across a sub-k bridge needs read pairs spanning the seam
            if bspan {
                let mut keep: Vec<i64> = Vec::with_capacity(cands.len());
                for &x in &cands {
                    if self.bridge_spanned(walk, e, x, u_to_loc, budget, lam, fl, stats, xn) {
                        keep.push(x);
                    }
                }
                if keep.is_empty() {
                    return false;
                }
                cands = keep;
            }

            if cands.len() == 1 {
                let x = cands[0];
                let v = x >> 1;
                let vu = v as usize;
                if fl.enable_flow_prune != 0
                    && lam > 0.0
                    && self.length[vu] <= fl.flow_max_bp
                    && self.depth[vu] <= fl.flow_lo * self.depth[u as usize]
                    && self.flow_z(vu, lam, 1.0) <= fl.flow_zmax
                    && self.cands_of(x ^ 1, u_to_loc, budget, used).is_empty()
                {
                    stats.stop_lowflow_spur += 1;
                    return false;
                }
                used[u_to_loc[&v]] += 1;
                walk.push((v, (x & 1) == 0));
                continue;
            }

            // 2) Simple 1-hop bubble + 2b) 0-node direct-edge indel bubble
            if cands.len() == 2 {
                let c0 = cands[0];
                let c1 = cands[1];
                let o1 = self.cands_of(c0 ^ 1, u_to_loc, budget, used);
                let o2 = self.cands_of(c1 ^ 1, u_to_loc, budget, used);
                if o1.len() == 1
                    && o2.len() == 1
                    && (o1[0] >> 1) == (o2[0] >> 1)
                    && (c0 >> 1) != (c1 >> 1)
                    && !self.is_repeat_bubble(u, c0 >> 1, c1 >> 1, o1[0] >> 1, u_to_loc, budget, lam, fl)
                {
                    let (pick, other) = if self.depth[(c0 >> 1) as usize] >= self.depth[(c1 >> 1) as usize] {
                        (c0, c1)
                    } else {
                        (c1, c0)
                    };
                    let oloc = u_to_loc[&(other >> 1)];
                    used[oloc] = budget[oloc];
                    stats.pop_bubble += 1;
                    let v = pick >> 1;
                    used[u_to_loc[&v]] += 1;
                    walk.push((v, (pick & 1) == 0));
                    continue;
                }
                if fl.enable_superbubble != 0 {
                    let indel = if self.has_edge(c0 ^ 1, c1) && !self.has_edge(c1 ^ 1, c0) {
                        Some((c0, c1))
                    } else if self.has_edge(c1 ^ 1, c0) && !self.has_edge(c0 ^ 1, c1) {
                        Some((c1, c0))
                    } else {
                        None
                    };
                    if let Some((ins_x, sink_x)) = indel {
                        let ins_u = ins_x >> 1;
                        let sink_u = sink_x >> 1;
                        let mut allowed = HashSet::new();
                        allowed.insert(u);
                        allowed.insert(ins_u);
                        allowed.insert(sink_u);
                        if self.length[ins_u as usize] <= 2500
                            && self.is_closed_node(ins_u, u_to_loc, &allowed)
                        {
                            let pick = if self.depth[ins_u as usize] >= 0.5 * self.depth[sink_u as usize] {
                                ins_x
                            } else {
                                let iloc = u_to_loc[&ins_u];
                                used[iloc] = budget[iloc];
                                sink_x
                            };
                            stats.pop_indel_bubble += 1;
                            let v = pick >> 1;
                            used[u_to_loc[&v]] += 1;
                            walk.push((v, (pick & 1) == 0));
                            continue;
                        }
                    }
                }
            }

            // 3) Closed bounded-BFS superbubble popping
            if fl.enable_superbubble != 0 {
                if let Some((best_pth, consume)) = self.pop_superbubble(&cands, u, u_to_loc, budget, used) {
                    for cu in consume {
                        let cloc = u_to_loc[&cu];
                        used[cloc] = budget[cloc];
                    }
                    for ex_ent in best_pth {
                        let v = ex_ent >> 1;
                        let vloc = u_to_loc[&v];
                        if used[vloc] >= budget[vloc] {
                            break;
                        }
                        used[vloc] += 1;
                        walk.push((v, (ex_ent & 1) == 0));
                    }
                    stats.pop_superbubble += 1;
                    continue;
                }
            }

            // 4) Non-destructive medium dead-end tip bypass
            if fl.enable_med_tip != 0 {
                let non_med: Vec<i64> = cands
                    .iter()
                    .copied()
                    .filter(|&x| !self.is_med_deadend_tip(x))
                    .collect();
                if non_med.len() == 1 {
                    let x = non_med[0];
                    let v = x >> 1;
                    used[u_to_loc[&v]] += 1;
                    walk.push((v, (x & 1) == 0));
                    stats.bypass_med_tip += 1;
                    continue;
                }
            }

            // 5) PE-window + 2-hop look-ahead at repeats
            let window = self.window_of(walk, true);
            let mut sc: Vec<(i32, f64, i64)> = Vec::with_capacity(cands.len());
            for &x in &cands {
                let v = (x >> 1) as usize;
                let mut s = self.support_window(&window, v);
                let on = self.cands_of(x ^ 1, u_to_loc, budget, used);
                if (self.length[v] as f64) < self.window_bp && !on.is_empty() {
                    let mut best_on = f64::NEG_INFINITY;
                    for &y in &on {
                        let sy = self.support_window(&window, (y >> 1) as usize);
                        if sy > best_on {
                            best_on = sy;
                        }
                    }
                    s += best_on;
                }
                let tip = on.is_empty() && self.length[v] < 500;
                sc.push((if tip { 0 } else { 1 }, s, x));
            }
            sc.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)).then(b.2.cmp(&a.2)));
            let best = sc[0];
            let second = sc[1];
            let pick = if best.0 > second.0 && best.1 >= second.1 {
                best.2
            } else if best.0 == second.0 && best.1 >= fl.min_pe && best.1 >= fl.ratio * second.1.max(0.5) {
                best.2
            } else {
                match cands.len().min(4) {
                    2 => stats.stop_ambig_2 += 1,
                    3 => stats.stop_ambig_3 += 1,
                    _ => stats.stop_ambig_4 += 1,
                }
                return false;
            };
            let v = pick >> 1;
            used[u_to_loc[&v]] += 1;
            walk.push((v, (pick & 1) == 0));
        }
        false
    }

    fn drop_redundant(
        &self,
        walks: Vec<Walk>,
        u_to_loc: &HashMap<i64, usize>,
        lam: f64,
        stats: &mut WalkStatsC,
    ) -> Vec<Walk> {
        let mut owner: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut outward: HashSet<i64> = HashSet::new();
        let is_c: Vec<bool> = walks.iter().map(|w| self.is_circ(w)).collect();
        for (i, w) in walks.iter().enumerate() {
            for &(u, _) in w {
                let entry = owner.entry(u).or_default();
                if entry.last() != Some(&i) {
                    entry.push(i);
                }
            }
            if !is_c[i] && !w.is_empty() {
                outward.insert(enter_end(w[0].0, w[0].1));
                outward.insert(leave_end(w[w.len() - 1].0, w[w.len() - 1].1));
            }
        }
        let k1 = (self.k - 1) as i64;
        let mut keep = Vec::with_capacity(walks.len());
        for (i, w) in walks.into_iter().enumerate() {
            if w.is_empty() {
                continue;
            }
            let sum_l: i64 = w.iter().map(|&(u, _)| self.length[u as usize] as i64).sum();
            let bp = sum_l - k1 * ((w.len() as i64) - 1);
            if bp > 2500 || is_c[i] {
                keep.push(w);
                continue;
            }
            let mut sum_dw = 0.0f64;
            let mut sum_w = 0.0f64;
            for &(u, _) in &w {
                let wt = (self.length[u as usize].max(1)) as f64;
                sum_dw += self.depth[u as usize] * wt;
                sum_w += wt;
            }
            let wd = sum_dw / sum_w;
            let mut att_max = f64::NEG_INFINITY;
            let mut has_att = false;
            let mut ok = true;
            let mut side_branch = false;
            let ends2 = [enter_end(w[0].0, w[0].1), leave_end(w[w.len() - 1].0, w[w.len() - 1].1)];
            for e in ends2 {
                for &x in self.raw_nbrs(e) {
                    let v = x >> 1;
                    if !u_to_loc.contains_key(&v) {
                        continue;
                    }
                    let has_other = owner
                        .get(&v)
                        .map(|lst| lst.iter().any(|&oi| oi != i))
                        .unwrap_or(false);
                    if !has_other {
                        ok = false;
                    } else {
                        has_att = true;
                        let dv = self.depth[v as usize];
                        if dv > att_max {
                            att_max = dv;
                        }
                        if !outward.contains(&x) {
                            side_branch = true;
                        }
                    }
                }
            }
            if ok
                && side_branch
                && has_att
                && wd <= 0.25 * att_max
                && (lam <= 0.0 || self.flow_z(w[0].0 as usize, lam, 1.0) <= -3.0)
            {
                stats.drop_redundant_branch += 1;
                continue;
            }
            keep.push(w);
        }
        keep
    }

    #[allow(clippy::too_many_arguments)]
    fn join_walks(
        &self,
        walks: Vec<Walk>,
        u_to_loc: &HashMap<i64, usize>,
        budget: &[i32],
        used: &[i32],
        lam: f64,
        fl: &WalkTraceFlags,
        spanned_exit: &HashMap<i64, HashSet<i64>>,
        stats: &mut WalkStatsC,
        xn: &[bool],
    ) -> Vec<Walk> {
        let policy = fl.join_policy;
        let span = policy == 3;
        let reach = self.window_bp;
        const MAX_HOPS: usize = 8;
        const MAX_BP: i64 = 3000;
        const MAX_VISIT: usize = 400;
        const MIN_PE: f64 = 2.0;
        const RATIO: f64 = 2.0;
        const PATH_FLOW: f64 = 0.3;
        const HUB_MAX: f64 = 3.0;
        const ANCHOR_BP: i64 = 5000;
        const MAX_FOREIGN_BP: i64 = 1500;

        let mut placed: HashMap<i64, i32> = HashMap::new();
        for w in &walks {
            for &(u, _) in w {
                *placed.entry(u).or_insert(0) += 1;
            }
        }
        let circ: Vec<bool> = walks.iter().map(|w| self.is_circ(w)).collect();
        let mut out_end: HashMap<i64, (usize, u8)> = HashMap::new();
        for (i, w) in walks.iter().enumerate() {
            if circ[i] || w.is_empty() {
                continue;
            }
            out_end.insert(enter_end(w[0].0, w[0].1), (i, 0));
            let r = leave_end(w[w.len() - 1].0, w[w.len() - 1].1);
            if !out_end.contains_key(&r) {
                out_end.insert(r, (i, 1));
            }
        }
        if out_end.is_empty() {
            return walks;
        }
        let k1 = (self.k - 1) as i64;
        let wlen: Vec<i64> = walks
            .iter()
            .map(|w| {
                let sl: i64 = w.iter().map(|&(u, _)| self.length[u as usize] as i64).sum();
                sl - k1 * ((w.len() as i64) - 1)
            })
            .collect();

        let free_ok = |v: i64, flank_d: f64| -> bool {
            if u_to_loc.contains_key(&v) {
                let pv = *placed.get(&v).unwrap_or(&0);
                if pv == 0 {
                    return true;
                }
                if self.length[v as usize] >= 15_000 || lam <= 0.0 {
                    return false;
                }
                let res = self.depth[v as usize] - (pv as f64) * lam;
                return res >= 0.5 * lam && self.flow_z(v as usize, lam, (pv + 1) as f64) >= -2.5;
            }
            let dv = self.depth[v as usize];
            dv >= PATH_FLOW * flank_d && (lam <= 0.0 || dv <= HUB_MAX * lam)
        };

        let pe_support = |e: i64, f: i64, path: &[i64]| -> f64 {
            let (i, side) = out_end[&e];
            let (j, sj) = out_end[&f];
            let wa = self.window_of(&walks[i], side == 1);
            let mut wb: HashSet<i64> = self.window_of(&walks[j], sj == 1).into_iter().collect();
            for &x in path {
                wb.insert(x >> 1);
            }
            let mut sc = 0.0;
            for &a in &wa {
                for &b in &wb {
                    sc += self.pe_lookup_last(a as usize, b);
                }
            }
            sc
        };

        let seam_anchors = |i: usize, side: u8| -> Vec<i64> {
            let w = &walks[i];
            let mut out = Vec::new();
            let mut acc = 0i64;
            if side == 1 {
                for &(u, pl) in w.iter().rev() {
                    if (acc as f64) >= reach {
                        break;
                    }
                    if !self.is_multi(u, u_to_loc, budget, lam, xn) {
                        out.push(leave_end(u, pl));
                    }
                    acc += (self.length[u as usize] as i64) - k1;
                }
            } else {
                for &(u, pl) in w.iter() {
                    if (acc as f64) >= reach {
                        break;
                    }
                    if !self.is_multi(u, u_to_loc, budget, lam, xn) {
                        out.push(leave_end(u, !pl));
                    }
                    acc += (self.length[u as usize] as i64) - k1;
                }
            }
            out
        };

        let span_s = |e0: i64, f0: i64, path: &[i64]| -> f64 {
            let pbp: i64 = path
                .iter()
                .map(|&x| ((self.length[(x >> 1) as usize] as i64) - k1).max(1))
                .sum();
            if (pbp as f64) >= reach {
                return 0.0;
            }
            let (ia, sa) = out_end[&e0];
            let (ib, sb) = out_end[&f0];
            let aa = seam_anchors(ia, sa);
            let bb = seam_anchors(ib, sb);
            let mut acc = 0.0;
            for &a in &aa {
                for &b in &bb {
                    acc += self.end_pe(a, b);
                }
            }
            acc
        };

        let mut sorted_out: Vec<i64> = out_end.keys().copied().collect();
        sorted_out.sort_unstable();

        let mut choice: HashMap<i64, (i64, Vec<i64>, u8)> = HashMap::new();
        let mut targets: HashMap<i64, Vec<(i64, Vec<i64>)>> = HashMap::new();
        for &e in &sorted_out {
            let u0 = e >> 1;
            let flank_d = self.depth[u0 as usize];
            let mut found: HashMap<i64, Vec<i64>> = HashMap::new();
            let mut q: VecDeque<(i64, Vec<i64>, i64)> = VecDeque::new();
            q.push_back((e, Vec::new(), 0));
            let mut nvis = 0usize;
            let mut seen: HashSet<(i64, usize)> = HashSet::new();
            while let Some((cur, path, bp)) = q.pop_front() {
                if nvis >= MAX_VISIT {
                    break;
                }
                for &x in self.raw_nbrs(cur) {
                    nvis += 1;
                    if out_end.contains_key(&x) {
                        let replace = match found.get(&x) {
                            None => true,
                            Some(prev) => path.len() < prev.len(),
                        };
                        if replace {
                            found.insert(x, path.clone());
                        }
                        continue;
                    }
                    let v = x >> 1;
                    if path.len() >= MAX_HOPS || seen.contains(&(x, path.len())) {
                        continue;
                    }
                    let nbp = bp + ((self.length[v as usize] as i64) - k1).max(1);
                    if nbp > MAX_BP || v == u0 || path.iter().any(|&y| (y >> 1) == v) {
                        continue;
                    }
                    if !free_ok(v, flank_d) {
                        continue;
                    }
                    seen.insert((x, path.len()));
                    let mut np = path.clone();
                    np.push(x);
                    q.push_back((x ^ 1, np, nbp));
                }
            }
            let src_long = wlen[out_end[&e].0] >= ANCHOR_BP;
            let mut t_list: Vec<(i64, Vec<i64>)> = found.into_iter().filter(|&(f, _)| f != e).collect();
            t_list.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then(a.0.cmp(&b.0)));
            let mut filtered: Vec<(i64, Vec<i64>)> = Vec::new();
            for (f, p) in t_list {
                let fbp: i64 = p
                    .iter()
                    .filter(|&&x| !u_to_loc.contains_key(&(x >> 1)))
                    .map(|&x| ((self.length[(x >> 1) as usize] as i64) - k1).max(1))
                    .sum();
                if fbp > 0 && (fbp > MAX_FOREIGN_BP || !src_long || wlen[out_end[&f].0] < ANCHOR_BP) {
                    continue;
                }
                filtered.push((f, p));
            }
            if filtered.is_empty() {
                continue;
            }
            if span {
                targets.insert(e, filtered.clone());
            }
            if filtered.len() == 1 {
                let (f, p) = filtered.into_iter().next().unwrap();
                choice.insert(e, (f, p, 0));
                continue;
            }
            if span {
                let mut sp_sc: Vec<(f64, i64, i64, Vec<i64>)> = filtered
                    .iter()
                    .map(|(f, p)| {
                        let s = span_s(e, *f, p);
                        (s, -(p.len() as i64), *f, p.clone())
                    })
                    .collect();
                sp_sc.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then(b.1.cmp(&a.1))
                        .then(b.2.cmp(&a.2))
                        .then(b.3.cmp(&a.3))
                });
                if sp_sc[0].0 >= MIN_PE && sp_sc[0].0 >= RATIO * sp_sc[1].0.max(0.5) {
                    let (_, _, f, p) = sp_sc.into_iter().next().unwrap();
                    choice.insert(e, (f, p, 2)); // 2 = "span"
                    continue;
                }
            }
            let mut scored: Vec<(f64, i64, i64, Vec<i64>)> = filtered
                .into_iter()
                .map(|(f, p)| {
                    let s = pe_support(e, f, &p);
                    (s, -(p.len() as i64), f, p)
                })
                .collect();
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then(b.1.cmp(&a.1))
                    .then(b.2.cmp(&a.2))
                    .then(b.3.cmp(&a.3))
            });
            if scored[0].0 >= MIN_PE && scored[0].0 >= RATIO * scored[1].0.max(0.5) {
                let (_, _, f, p) = scored.into_iter().next().unwrap();
                choice.insert(e, (f, p, 1)); // 1 = "pe"
            }
        }

        let span_alt = |e0: i64, f0: i64, first: i64| -> f64 {
            let mut alt = 0.0f64;
            if let Some(tlist) = targets.get(&e0) {
                for (f2, p2) in tlist {
                    if *f2 != f0 {
                        let sv = span_s(e0, *f2, p2);
                        if sv > alt {
                            alt = sv;
                        }
                    }
                }
            }
            let (ia, sa) = out_end[&e0];
            let aa = seam_anchors(ia, sa);
            for &x in self.raw_nbrs(e0) {
                if x != first {
                    let sv = self.span_pe(&aa, x, u_to_loc, reach);
                    if sv > alt {
                        alt = sv;
                    }
                }
            }
            alt
        };

        let span_ok = |e0: i64, f0: i64, path: &[i64]| -> bool {
            let s_v = span_s(e0, f0, path);
            let first_e = if path.is_empty() { f0 } else { path[0] };
            let first_f = if path.is_empty() { e0 } else { path[path.len() - 1] ^ 1 };
            let alt = span_alt(e0, f0, first_e).max(span_alt(f0, e0, first_f));
            s_v >= MIN_PE && s_v >= RATIO * alt.max(0.5)
        };

        let mut joins: HashMap<i64, (i64, Vec<i64>)> = HashMap::new();
        let mut extra: HashMap<i64, i32> = HashMap::new();
        let mut choice_keys: Vec<i64> = choice.keys().copied().collect();
        choice_keys.sort_unstable();

        for e in choice_keys {
            let (f, ref p, how) = choice[&e];
            if f < e || joins.contains_key(&e) || joins.contains_key(&f) {
                continue;
            }
            let Some((bf, ref bp, _)) = choice.get(&f) else {
                continue;
            };
            if *bf != e || bp.len() != p.len() {
                continue;
            }
            // capacity_ok
            let mut cap_ok = true;
            for &x in p {
                let v = x >> 1;
                let k_use = *placed.get(&v).unwrap_or(&0) + *extra.get(&v).unwrap_or(&0);
                if let Some(&loc) = u_to_loc.get(&v) {
                    if k_use < budget[loc] {
                        continue;
                    }
                    if self.length[v as usize] < 15_000
                        && lam > 0.0
                        && self.depth[v as usize] - (k_use as f64) * lam >= 0.5 * lam
                        && self.flow_z(v as usize, lam, (k_use + 1) as f64) >= -2.5
                    {
                        continue;
                    }
                    cap_ok = false;
                    break;
                } else if *extra.get(&v).unwrap_or(&0) > 0 {
                    cap_ok = false;
                    break;
                }
            }
            if !cap_ok {
                continue;
            }
            // Policy check: 0=all, 1=anchored, 2=two_copy, 3=spanned
            let anch = if policy != 0 {
                if out_end[&e].0 == out_end[&f].0 {
                    true
                } else if self.raw_nbrs(e).len() == 1
                    && self.raw_nbrs(f).len() == 1
                    && p.iter()
                        .all(|&x| self.raw_nbrs(x).len() == 1 && self.raw_nbrs(x ^ 1).len() == 1)
                {
                    true
                } else {
                    p.iter().any(|&x| !u_to_loc.contains_key(&(x >> 1)))
                        && !p
                            .iter()
                            .any(|&x| u_to_loc.contains_key(&(x >> 1)) && *placed.get(&(x >> 1)).unwrap_or(&0) > 0)
                }
            } else {
                false
            };
            let frc = span
                && !anch
                && p.is_empty()
                && (self.forced_exit(e, f, u_to_loc, budget, used, lam, fl, spanned_exit, xn)
                    || self.forced_exit(f, e, u_to_loc, budget, used, lam, fl, spanned_exit, xn))
                && !span_ok(e, f, p)
                && span_alt(e, f, f).max(span_alt(f, e, e)) < MIN_PE;
            if policy != 0 && !anch {
                let two_copy_ok = policy == 2
                    && lam > 0.0
                    && std::iter::once(e)
                        .chain(std::iter::once(f))
                        .chain(p.iter().copied())
                        .map(|x| self.depth[(x >> 1) as usize])
                        .fold(f64::NEG_INFINITY, f64::max)
                        < 2.5 * lam;
                let span_pass = span && (frc || span_ok(e, f, p));
                if !two_copy_ok && !span_pass {
                    stats.join_refused_unanchored += 1;
                    continue;
                }
            }
            // c28 F5 (+ W2): a join with a sub-k bridge hop needs two-sided spanning support unless single-copy total_links >= min_pe
            if span && fl.bridge_span != 0 {
                let br_tot_ok = |a_: i64, b_: i64| -> bool {
                    fl.bridge_total_links != 0
                        && !self.is_multi(a_ >> 1, u_to_loc, budget, lam, xn)
                        && !self.is_multi(b_ >> 1, u_to_loc, budget, lam, xn)
                        && self.bridge_total_links(a_, b_) >= MIN_PE
                };
                let mut hop_bridge = false;
                let mut prev = e;
                for &x in p.iter() {
                    if self.is_bridge(prev, x) && !br_tot_ok(prev, x) {
                        hop_bridge = true;
                    }
                    prev = x ^ 1;
                }
                if self.is_bridge(prev, f) && !br_tot_ok(prev, f) {
                    hop_bridge = true;
                }
                if hop_bridge && !span_ok(e, f, p) {
                    stats.join_refused_bridge += 1;
                    continue;
                }
            }
            if frc {
                stats.join_forced += 1;
            }
            for &x in p {
                *extra.entry(x >> 1).or_insert(0) += 1;
            }
            let p_fwd = p.clone();
            let p_rev: Vec<i64> = p.iter().rev().map(|&x| x ^ 1).collect();
            match (how, p.is_empty()) {
                (0, true) => stats.join_unique_direct += 1,
                (0, false) => stats.join_unique_path += 1,
                (2, true) => stats.join_span_direct += 1,
                (2, false) => stats.join_span_path += 1,
                (_, true) => stats.join_pe_direct += 1,
                (_, false) => stats.join_pe_path += 1,
            }
            joins.insert(e, (f, p_fwd));
            joins.insert(f, (e, p_rev));
        }

        if joins.is_empty() {
            return walks;
        }

        let oriented = |i: usize, start_end: i64| -> (Walk, i64) {
            let w = &walks[i];
            if enter_end(w[0].0, w[0].1) == start_end {
                (w.clone(), leave_end(w[w.len() - 1].0, w[w.len() - 1].1))
            } else {
                (
                    w.iter().rev().map(|&(u, pl)| (u, !pl)).collect(),
                    enter_end(w[0].0, w[0].1),
                )
            }
        };

        let mut visited = vec![false; walks.len()];
        let mut merged: Vec<Walk> = Vec::new();
        let mut starts: Vec<(usize, i64)> = Vec::new();
        for (i, w) in walks.iter().enumerate() {
            if circ[i] {
                visited[i] = true;
                merged.push(w.clone());
                continue;
            }
            let le = enter_end(w[0].0, w[0].1);
            let re = leave_end(w[w.len() - 1].0, w[w.len() - 1].1);
            if !joins.contains_key(&le) {
                starts.push((i, le));
            } else if !joins.contains_key(&re) {
                starts.push((i, re));
            }
        }
        let mut all_starts = starts;
        for i in 0..walks.len() {
            if !walks[i].is_empty() {
                all_starts.push((i, enter_end(walks[i][0].0, walks[i][0].1)));
            }
        }
        for (i, se) in all_starts {
            if visited[i] {
                continue;
            }
            let (mut chain, mut oe) = oriented(i, se);
            visited[i] = true;
            while let Some((f, p)) = joins.get(&oe) {
                let (j, _) = out_end[f];
                for &x in p {
                    chain.push((x >> 1, (x & 1) == 0));
                }
                if visited[j] {
                    break;
                }
                let (nxt, next_oe) = oriented(j, *f);
                visited[j] = true;
                chain.extend(nxt);
                oe = next_oe;
            }
            merged.push(chain);
        }
        stats.walks_before_join += walks.len() as i64;
        stats.walks_after_join += merged.len() as i64;
        merged
    }
}

/// Multi-core batch `trace_walks` across `n_bins` polymers packed in CSR arrays.
/// Returns flat packed result `(bin_walk_ptr, walk_step_ptr, step_u, step_plus)` for zero-copy C-ABI return.
pub struct BatchWalksOut {
    pub bin_walk_ptr: Vec<i64>,  // [n_bins + 1]
    pub walk_step_ptr: Vec<i64>, // [total_walks + 1]
    pub step_u: Vec<i64>,        // [total_steps]
    pub step_plus: Vec<u8>,      // [total_steps]
    pub stats: WalkStatsC,
}

pub fn trace_walks_batch_par(
    view: &WalkGraphView<'_>,
    bin_ptr: &[i64],
    nodes: &[i64],
    copies: &[i64],
    other_flow: Option<&[f64]>,
    fl: &WalkTraceFlags,
    threads: i32,
) -> BatchWalksOut {
    let n_bins = bin_ptr.len().saturating_sub(1);
    if n_bins == 0 {
        return BatchWalksOut {
            bin_walk_ptr: vec![0],
            walk_step_ptr: vec![0],
            step_u: Vec::new(),
            step_plus: Vec::new(),
            stats: WalkStatsC::default(),
        };
    }

    // LPT order by bin node count so a giant eukaryote bin doesn't tail-block a worker!
    let mut b_order: Vec<usize> = (0..n_bins).collect();
    b_order.sort_by(|&a, &b| {
        let la = bin_ptr[a + 1] - bin_ptr[a];
        let lb = bin_ptr[b + 1] - bin_ptr[b];
        lb.cmp(&la).then(a.cmp(&b))
    });

    let nt = resolve_threads(threads).min(n_bins.max(1));
    let mut per_bin: Vec<Vec<Walk>> = (0..n_bins).map(|_| Vec::new()).collect();
    let mut tot_stats = WalkStatsC::default();

    if nt <= 1 || n_bins == 1 {
        for b in 0..n_bins {
            let p0 = bin_ptr[b] as usize;
            let p1 = bin_ptr[b + 1] as usize;
            let oth = other_flow.map(|arr| &arr[p0..p1]);
            per_bin[b] = view.trace_one(&nodes[p0..p1], &copies[p0..p1], oth, fl, &mut tot_stats);
        }
    } else {
        // Strided LPT round-robin assignment to threads (deterministic, well-balanced)
        let mut results: Vec<(Vec<(usize, Vec<Walk>)>, WalkStatsC)> = Vec::with_capacity(nt);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for tid in 0..nt {
                let order_ref = &b_order;
                handles.push(s.spawn(move || {
                    let mut loc_out = Vec::new();
                    let mut loc_st = WalkStatsC::default();
                    let mut idx = tid;
                    while idx < n_bins {
                        let b = order_ref[idx];
                        let p0 = bin_ptr[b] as usize;
                        let p1 = bin_ptr[b + 1] as usize;
                        let oth = other_flow.map(|arr| &arr[p0..p1]);
                        let ws = view.trace_one(&nodes[p0..p1], &copies[p0..p1], oth, fl, &mut loc_st);
                        loc_out.push((b, ws));
                        idx += nt;
                    }
                    (loc_out, loc_st)
                }));
            }
            for h in handles {
                results.push(h.join().unwrap());
            }
        });
        for (chunk, lst) in results {
            tot_stats.add_assign(&lst);
            for (b, ws) in chunk {
                per_bin[b] = ws;
            }
        }
    }

    let mut bin_walk_ptr = Vec::with_capacity(n_bins + 1);
    let mut walk_step_ptr = Vec::new();
    let mut step_u = Vec::new();
    let mut step_plus = Vec::new();
    bin_walk_ptr.push(0i64);
    walk_step_ptr.push(0i64);

    for ws in per_bin {
        for w in ws {
            for (u, pl) in w {
                step_u.push(u);
                step_plus.push(if pl { 1 } else { 0 });
            }
            walk_step_ptr.push(step_u.len() as i64);
        }
        bin_walk_ptr.push((walk_step_ptr.len() - 1) as i64);
    }

    BatchWalksOut {
        bin_walk_ptr,
        walk_step_ptr,
        step_u,
        step_plus,
        stats: tot_stats,
    }
}

/// Fast single-pass 6-frame stop-free ORF base coverage (exact drop-in for `replicon_filter._orf_cover`!).
/// Scans each base once (zero O(n) diff-array allocation) and unions qualifying [start, end) intervals.
pub fn orf_cover_ascii(seq: &[u8], min_codons: usize) -> usize {
    let n = seq.len();
    let min_nt = 3 * min_codons;
    if n < min_nt || min_nt == 0 {
        return 0;
    }
    let lut = &BASE_LUT;
    let mut rs_fwd = [0usize, 1, 2];
    let mut rs_rev = [0usize, 1, 2];
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity((n / min_nt.max(1)).min(4096) + 8);

    let mut a = unsafe { *lut.get_unchecked(*seq.get_unchecked(0) as usize) };
    let mut b = unsafe { *lut.get_unchecked(*seq.get_unchecked(1) as usize) };
    let mut fr = 0usize;
    let limit = n - 2;
    for p in 0..limit {
        let c = unsafe { *lut.get_unchecked(*seq.get_unchecked(p + 2) as usize) };
        if a == 4 || b == 4 || c == 4 {
            let sf = rs_fwd[fr];
            if p >= sf && p - sf >= min_nt {
                intervals.push((sf, p));
            }
            rs_fwd[fr] = p + 3;
            let sr = rs_rev[fr];
            if p >= sr && p - sr >= min_nt {
                intervals.push((sr, p));
            }
            rs_rev[fr] = p + 3;
        } else {
            if a == 3 && ((b == 0 && (c == 0 || c == 2)) || (b == 2 && c == 0)) {
                let sf = rs_fwd[fr];
                if p >= sf && p - sf >= min_nt {
                    intervals.push((sf, p));
                }
                rs_fwd[fr] = p + 3;
            }
            if c == 0 && ((b == 3 && (a == 3 || a == 1)) || (b == 1 && a == 3)) {
                let sr = rs_rev[fr];
                if p >= sr && p - sr >= min_nt {
                    intervals.push((sr, p));
                }
                rs_rev[fr] = p + 3;
            }
        }
        a = b;
        b = c;
        fr = if fr == 2 { 0 } else { fr + 1 };
    }
    for f in 0..3 {
        if f <= n {
            let p_end = f + ((n - f) / 3) * 3;
            if p_end >= rs_fwd[f] && p_end - rs_fwd[f] >= min_nt {
                intervals.push((rs_fwd[f], p_end));
            }
            if p_end >= rs_rev[f] && p_end - rs_rev[f] >= min_nt {
                intervals.push((rs_rev[f], p_end));
            }
        }
    }
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut tot = 0usize;
    let (mut cur_s, mut cur_e) = intervals[0];
    for &(s, e) in &intervals[1..] {
        if s <= cur_e {
            if e > cur_e {
                cur_e = e;
            }
        } else {
            tot += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    tot += cur_e - cur_s;
    tot
}

/// Parallel batch 6-frame ORF covered base counts over concatenated sequences `(seq_buf, seq_off)`.
/// Uses LPT (longest-first strided) scheduling so giant contigs do not tail-block a single worker.
pub fn orf_cover_batch_par(
    seq_buf: &[u8],
    seq_off: &[i64],
    min_codons: usize,
    out_cov: &mut [i64],
    threads: i32,
) {
    let n = out_cov.len();
    if n == 0 {
        return;
    }
    let nt = resolve_threads(threads).min(n.max(1));
    if nt <= 1 || n < 4 {
        for i in 0..n {
            let s0 = seq_off[i] as usize;
            let s1 = seq_off[i + 1] as usize;
            out_cov[i] = orf_cover_ascii(&seq_buf[s0..s1], min_codons) as i64;
        }
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let la = seq_off[a + 1] - seq_off[a];
        let lb = seq_off[b + 1] - seq_off[b];
        lb.cmp(&la)
    });
    let mut per_t: Vec<Vec<(usize, i64)>> = (0..nt).map(|_| Vec::new()).collect();
    let order_ref = &order;
    thread::scope(|s| {
        for (tid, slot) in per_t.iter_mut().enumerate() {
            s.spawn(move || {
                let mut loc = Vec::with_capacity((n / nt) + 2);
                let mut idx = tid;
                while idx < n {
                    let i = order_ref[idx];
                    let s0 = seq_off[i] as usize;
                    let s1 = seq_off[i + 1] as usize;
                    let cov = orf_cover_ascii(&seq_buf[s0..s1], min_codons) as i64;
                    loc.push((i, cov));
                    idx += nt;
                }
                *slot = loc;
            });
        }
    });
    for chunk in per_t {
        for (i, cov) in chunk {
            out_cov[i] = cov;
        }
    }
}
