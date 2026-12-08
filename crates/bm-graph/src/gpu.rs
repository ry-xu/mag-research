// gpu.rs — Apple Metal unified-memory GPU acceleration for bm-graph (EC + super-k-mer counting + Bloom mercy).
// Zero external Rust crates; automatic CPU fallback when --cpu is passed or Metal is unavailable.
use crate::io::{par_fold, EcUndoLog, Reads};
use crate::kmer::{Kctx, Km};
use crate::table::{for_kmers, FTable, Shard};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

#[cfg(target_os = "macos")]
extern "C" {
    fn bm_gpu_available() -> i32;
    fn bm_gpu_alloc(bytes: usize) -> *mut u8;
    fn bm_gpu_free(p: *mut u8);
    fn bm_gpu_ec_run(
        reads_2bit: *mut u8,
        rbytes: usize,
        off: *const u64,
        lens: *mut u32,
        nsegs: usize,
        k: i32,
        maxfix: i32,
        nomask: i32,
        nblk: u32,
        stats_out: *mut u64,
        t_part_out: *mut f64,
        t_bloom_out: *mut f64,
        t_ec_out: *mut f64,
    ) -> i32;
    fn bm_gpu_count_run(
        w: i32,
        k: i32,
        minc: i32,
        reads_2bit: *const u8,
        rbytes: usize,
        r_off: *const u64,
        r_lens: *const u32,
        n_rsegs: usize,
        ctg_bytes: *const u8,
        cbytes: usize,
        c_off: *const u64,
        n_pseudo: usize,
        n_ctgs: usize,
        batch_bytes: usize,
        emit_cb: extern "C" fn(*mut c_void, i32, *const u64, *const u64, *const u32, *const u32),
        emit_ctx: *mut c_void,
        bloom_out: *mut u32,
        bloom_nblk: u32,
        t_part_out: *mut f64,
        t_cnt_out: *mut f64,
    ) -> i32;
}

pub fn available() -> bool {
    #[cfg(target_os = "macos")]
    unsafe { bm_gpu_available() != 0 }
    #[cfg(not(target_os = "macos"))]
    { false }
}

/// Page-aligned GPU-wrappable buffer freed immediately via gpu_free on Drop.
struct GpuBuf {
    ptr: *mut u8,
    bytes: usize,
}
impl GpuBuf {
    #[cfg(target_os = "macos")]
    fn alloc(bytes: usize) -> Option<Self> {
        let b = bytes.max(16384);
        let ptr = unsafe { bm_gpu_alloc(b) };
        if ptr.is_null() { None } else { Some(GpuBuf { ptr, bytes: b }) }
    }
    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}
impl Drop for GpuBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.ptr.is_null() {
            unsafe { bm_gpu_free(self.ptr); }
        }
    }
}

/// Byte-aligned 2-bit packed ACGT segments split at N, ready for zero-copy Metal wrapping.
struct GpuSegs {
    buf: GpuBuf,
    rbytes: usize,
    off: Vec<u64>,        // base offset (multiple of 4) per segment, length nsegs + 1
    lens_buf: GpuBuf,     // gpu_alloc'd u32 array of segment lengths (length nsegs)
    nsegs: usize,
    meta: Vec<(u32, u16, u16)>, // (read_idx, read_start, orig_len) for mapping EC edits back to Reads
}

#[cfg(target_os = "macos")]
fn pack_reads_for_gpu(reads: &Reads, min_seg: usize, threads: usize, keep_meta: bool) -> Option<GpuSegs> {
    let nr = reads.n();
    let chunks: Vec<(Vec<u8>, Vec<u32>, Vec<(u32, u16, u16)>)> = par_fold(
        nr,
        4096,
        threads,
        || (Vec::new(), Vec::new(), Vec::new()),
        |(bytes, lens, meta), a, b| {
            let mut rb = Vec::new();
            for r in a..b {
                if !reads.is_active(r) {
                    continue;
                }
                reads.get_into(r, &mut rb);
                let l = rb.len();
                let mut i = 0usize;
                while i < l {
                    while i < l && rb[i] > 3 {
                        i += 1;
                    }
                    let st = i;
                    while i < l && rb[i] <= 3 {
                        i += 1;
                    }
                    let sl = i - st;
                    if sl >= min_seg {
                        let nb = (sl + 3) >> 2;
                        let start_len = bytes.len();
                        bytes.resize(start_len + nb, 0u8);
                        let dst = &mut bytes[start_len..start_len + nb];
                        for j in 0..sl {
                            dst[j >> 2] |= rb[st + j] << (2 * (j & 3));
                        }
                        lens.push(sl as u32);
                        if keep_meta {
                            meta.push((r as u32, st as u16, sl as u16));
                        }
                    }
                }
            }
        },
    );
    let tot_bytes: usize = chunks.iter().map(|c| c.0.len()).sum();
    let nsegs: usize = chunks.iter().map(|c| c.1.len()).sum();
    if nsegs == 0 {
        return None;
    }
    let mut buf = GpuBuf::alloc(tot_bytes + 64)?;
    let lens_buf = GpuBuf::alloc((nsegs * 4) + 64)?;
    let mut off = Vec::with_capacity(nsegs + 1);
    let mut meta = if keep_meta { Vec::with_capacity(nsegs) } else { Vec::new() };
    let dst_b = buf.as_mut_slice();
    let dst_l = unsafe { std::slice::from_raw_parts_mut(lens_buf.ptr as *mut u32, nsegs) };
    let mut bpos = 0usize;
    let mut spos = 0usize;
    for (cb, cl, cm) in chunks {
        dst_b[bpos..bpos + cb.len()].copy_from_slice(&cb);
        let mut local_b = bpos;
        for &sl in &cl {
            off.push((local_b as u64) * 4);
            dst_l[spos] = sl;
            spos += 1;
            local_b += ((sl as usize) + 3) >> 2;
        }
        bpos += cb.len();
        if keep_meta {
            meta.extend_from_slice(&cm);
        }
    }
    off.push((bpos as u64) * 4);
    Some(GpuSegs { buf, rbytes: tot_bytes, off, lens_buf, nsegs, meta })
}

#[cfg(target_os = "macos")]
#[allow(dead_code)]
pub fn correct_reads_gpu(
    reads: &mut Reads,
    ec_k: usize,
    ec_trim: bool,
    threads: usize,
    local_bin: bool,
) -> Option<EcUndoLog> {
    if !available() || ec_k > 31 {
        return None;
    }
    let t0 = Instant::now();
    let segs = pack_reads_for_gpu(reads, ec_k, threads, true)?;
    // Size blocked Bloom to ~24 bits per expected distinct k-mer (clamped to 16 MB .. 512 MB)
    let est_kmers = (reads.bases() / 8).max(1_000_000);
    let nblk = ((est_kmers * 24 / 512) as u32).clamp(262_144, 8_388_608);
    let mut stats = [0u64; 4];
    let (mut tp, mut tb, mut te) = (0.0f64, 0.0f64, 0.0f64);
    let ok = unsafe {
        bm_gpu_ec_run(
            segs.buf.ptr,
            segs.rbytes,
            segs.off.as_ptr(),
            segs.lens_buf.ptr as *mut u32,
            segs.nsegs,
            ec_k as i32,
            4,
            if local_bin || !ec_trim { 1 } else { 0 },
            nblk,
            stats.as_mut_ptr(),
            &mut tp,
            &mut tb,
            &mut te,
        )
    };
    if ok == 0 {
        return None;
    }
    // Apply GPU corrections & tail-masks back to `reads` while recording exact EcUndoLog!
    let mut undo = EcUndoLog { edits: Vec::new(), masks: Vec::new(), had_n: reads.has_n };
    let new_lens = unsafe { std::slice::from_raw_parts(segs.lens_buf.ptr as *const u32, segs.nsegs) };
    let packed = segs.buf.as_slice();
    let mut n_edits = 0usize;
    let mut n_masks = 0usize;
    for si in 0..segs.nsegs {
        let (r_idx, r_st, orig_len) = segs.meta[si];
        let new_len = (new_lens[si] as usize).min(orig_len as usize);
        let base_off = reads.off[r_idx as usize] + r_st as u64;
        let b0 = (segs.off[si] >> 2) as usize;
        for j in 0..new_len {
            let nb = (packed[b0 + (j >> 2)] >> (2 * (j & 3))) & 3;
            let gpos = base_off + j as u64;
            let w = (gpos >> 5) as usize;
            let sh = 2 * (gpos & 31);
            let old_b = ((reads.seq[w] >> sh) & 3) as u8;
            if nb != old_b {
                undo.edits.push((gpos, old_b));
                let mask = !(3u64 << sh);
                reads.seq[w] = (reads.seq[w] & mask) | ((nb as u64) << sh);
                n_edits += 1;
            }
        }
        for j in new_len..(orig_len as usize) {
            let gpos = base_off + j as u64;
            if !reads.is_n(gpos) {
                undo.masks.push(gpos);
                reads.set_n(gpos);
                n_masks += 1;
            }
        }
    }
    eprintln!(
        "[ec-gpu k={}] corrected {} bases, tail-masked {} bases ({} weak reads) [part={:.2}s bloom={:.2}s ec={:.2}s tot={:.2}s]",
        ec_k, n_edits, n_masks, stats[0], tp, tb, te, t0.elapsed().as_secs_f64()
    );
    Some(undo)
}

#[cfg(not(target_os = "macos"))]
#[allow(dead_code)]
pub fn correct_reads_gpu(_reads: &mut Reads, _ec_k: usize, _ec_trim: bool, _threads: usize, _local_bin: bool) -> Option<EcUndoLog> {
    None
}

#[inline(always)]
fn mix64_gpu(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[inline(always)]
fn bloom_key_gpu<const N: usize>(key: &Km<N>) -> u64 {
    if N == 1 {
        key.0[0]
    } else {
        // Matches khash<W> in gpu/gpu_count.mm (W=2 for N=2, W=4 with zero-padded w[3]=0 for N=3/4)!
        let gw = if N == 2 { 2 } else { 4 };
        let mut h = 0x9e3779b97f4a7c15u64;
        for i in 0..gw {
            let wi = if i < N { key.0[i] } else { 0u64 };
            h = mix64_gpu(h ^ wi).wrapping_add(i as u64);
        }
        h
    }
}

#[inline(always)]
fn bloom_insert_atomic(b: &[AtomicU32], nblk: u32, key: u64) {
    let h = mix64_gpu(key ^ 0x2545F4914F6CDD1Du64);
    let blk = (((h & 0xffff_ffff) * (nblk as u64)) >> 32) as usize;
    let h2 = mix64_gpu(h);
    let base = blk * 16;
    for i in 0..6 {
        let bit = ((h2 >> (9 * i)) & 511) as usize;
        unsafe { b.get_unchecked(base + (bit >> 5)) }.fetch_or(1u32 << (bit & 31), Relaxed);
    }
}

#[inline(always)]
fn bloom_has_w1(b: &[u32], nblk: u32, key: u64) -> bool {
    let h = mix64_gpu(key ^ 0x2545F4914F6CDD1Du64);
    let blk = (((h & 0xffff_ffff) * (nblk as u64)) >> 32) as usize;
    let h2 = mix64_gpu(h);
    let base = blk * 16;
    for i in 0..6 {
        let bit = ((h2 >> (9 * i)) & 511) as usize;
        if (unsafe { *b.get_unchecked(base + (bit >> 5)) } & (1u32 << (bit & 31))) == 0 {
            return false;
        }
    }
    true
}

/// GPU-populated 64-byte blocked Bloom filter for fast L2/SLC-resident W=1 miss rejection (0 false negatives!).
unsafe impl Sync for GpuBloom {}
unsafe impl Send for GpuBloom {}
pub struct GpuBloom {
    #[cfg(target_os = "macos")]
    buf: GpuBuf,
    nblk: u32,
}
impl GpuBloom {
    #[inline(always)]
    pub fn has(&self, key: u64) -> bool {
        #[cfg(target_os = "macos")]
        {
            let sl = unsafe { std::slice::from_raw_parts(self.buf.ptr as *const u32, (self.nblk as usize) * 16) };
            bloom_has_w1(sl, self.nblk, key)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (key, self.nblk);
            true
        }
    }
}

/// Exact CPU-parity junction acceptance (`sup >= junc_sup` k-mers with raw read count >= 1) +
/// compaction of unaccepted junction-only k-mers and stripping of the FORCED bit (bit 15).
fn accept_and_compact_juncs<const N: usize>(
    t: &mut FTable<N>,
    junc: Vec<Vec<u8>>,
    prev_k: usize,
    min_count: u32,
    junc_sup: usize,
    bloom_mut: Option<(&[AtomicU32], u32)>,
    threads: usize,
) {
    const FORCED: u16 = 0x8000;
    const COUNT_MASK: u16 = 0x7FFF;
    let k = t.k;
    let c = Kctx::new(k);
    let nshards = t.shards.len();
    let smask = nshards - 1;
    let min_c = min_count.min(COUNT_MASK as u32) as u16;
    let had_junc = !junc.is_empty();

    if had_junc {
        let shards_ref = &t.shards;
        let acc: usize = par_fold(junc.len(), 256, threads, || 0usize, |acc, a, b| {
            let mut ids: Vec<(usize, usize)> = Vec::new();
            for r in a..b {
                let s = &junc[r];
                if s.len() < k {
                    continue;
                }
                ids.clear();
                let mut sup = 0usize;
                for_kmers::<N, _>(s, &c, |p, x| {
                    let (key, _) = x.canon();
                    let h = key.hash();
                    let sh_i = (h as usize) & smask;
                    if let Some(slot) = shards_ref[sh_i].find(&key, h) {
                        if p + prev_k < k && (shards_ref[sh_i].cnt_at(slot) & COUNT_MASK) >= 1 {
                            sup += 1;
                        }
                        ids.push((sh_i, slot));
                    }
                });
                if sup >= junc_sup {
                    *acc += 1;
                    for &(sh_i, slot) in &ids {
                        shards_ref[sh_i].or_cnt(slot, FORCED);
                    }
                    if let Some((bl, nblk)) = bloom_mut {
                        for_kmers::<N, _>(s, &c, |_, x| {
                            bloom_insert_atomic(bl, nblk, bloom_key_gpu(&x.canon().0));
                        });
                    }
                }
            }
        })
        .into_iter()
        .sum();
        eprintln!("[table-gpu k={}] junctions accepted {} of {}", k, acc, junc.len());
    }
    drop(junc);

    let shards_m: Vec<Mutex<Shard<N>>> = std::mem::take(&mut t.shards).into_iter().map(Mutex::new).collect();
    if had_junc {
        par_fold(nshards, 16, threads, || (), |_, a, b| {
            for s in a..b {
                let mut sh = shards_m[s].lock().unwrap();
                let keep = |v: u16| (v & COUNT_MASK) >= min_c || (v & FORCED) != 0;
                let mut nk = 0usize;
                sh.for_each_occupied(s, |i, _| {
                    if keep(sh.cnt_at(i)) {
                        nk += 1;
                    }
                });
                let mut ns = Shard::new((nk * 118 / 100 + 16).max(16));
                sh.for_each_occupied(s, |i, key| {
                    let v = sh.cnt_at(i);
                    if keep(v) {
                        let j = ns.insert(&key, key.hash());
                        ns.set_cnt(j, (v & COUNT_MASK).max(1));
                        ns.set_obs(j, sh.obs_at(i));
                    }
                });
                *sh = ns;
            }
        });
    } else {
        par_fold(nshards, 32, threads, || (), |_, a, b| {
            for s in a..b {
                let sh = shards_m[s].lock().unwrap();
                sh.for_each_occupied(s, |i, _| {
                    let cur = sh.cnt_at(i);
                    if cur != 0 {
                        sh.set_cnt(i, (cur & COUNT_MASK).max(1));
                    }
                });
            }
        });
    }
    t.shards = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut tot = 0usize;
    for s in 0..nshards {
        t.base[s] = tot;
        tot += t.shards[s].cap;
    }
    t.total = tot;
}

/// Bloom-accelerated exact mercy scan delegating directly to `table::add_mercy_with_filter`
/// (guarantees 100% GPU == CPU bit-for-bit parity with zero duplicate mercy logic!).
fn add_mercy_bloom<const N: usize>(
    t: &mut FTable<N>,
    reads: &Reads,
    bloom: Option<(&[u32], u32)>,
    threads: usize,
    mercy_llr_min: f64,
    mercy_abstain: bool,
) {
    crate::table::add_mercy_with_filter(t, reads, threads, mercy_llr_min, mercy_abstain, |key| {
        if let Some((bl, nblk)) = bloom {
            bloom_has_w1(bl, nblk, bloom_key_gpu(key))
        } else {
            true
        }
    });
}

#[cfg(target_os = "macos")]
pub fn build_table_gpu<const N: usize>(
    reads: &Reads,
    pseudo: Vec<Vec<u8>>,
    junc: Vec<Vec<u8>>,
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
) -> Option<FTable<N>> {
    build_table_gpu_ex(reads, pseudo, junc, prev_k, k, min_count, threads, mercy, junc_sup, est, 0.0, true)
}

#[cfg(target_os = "macos")]
pub fn build_table_gpu_ex<const N: usize>(
    reads: &Reads,
    pseudo: Vec<Vec<u8>>,
    junc: Vec<Vec<u8>>,
    prev_k: usize,
    k: usize,
    min_count: u32,
    threads: usize,
    mercy: bool,
    junc_sup: usize,
    est: usize,
    mercy_llr_min: f64,
    mercy_abstain: bool,
) -> Option<FTable<N>> {
    if !available() {
        return None;
    }
    let t0 = Instant::now();
    let gpu_w: i32 = if N == 1 { 1 } else if N == 2 { 2 } else { 4 };
    let segs = pack_reads_for_gpu(reads, k, threads, false)?;

    // Pack pseudo contigs (ccv=2, FORCED) followed by candidate junctions (ccv=1) into 1-byte page-aligned buffer
    let mut ctg_buf_opt: Option<GpuBuf> = None;
    let mut c_off: Vec<u64> = Vec::new();
    let mut cbytes = 0usize;
    let mut n_pseudo = 0usize;
    let mut n_ctgs = 0usize;
    if !pseudo.is_empty() || !junc.is_empty() {
        let tot_cb: usize = pseudo.iter().filter(|p| p.len() >= k).map(|p| p.len()).sum::<usize>()
            + junc.iter().filter(|p| p.len() >= k).map(|p| p.len()).sum::<usize>();
        if tot_cb > 0 {
            let mut cb = GpuBuf::alloc(tot_cb + 64)?;
            let dst = cb.as_mut_slice();
            let mut pos = 0usize;
            for p in &pseudo {
                if p.len() >= k {
                    c_off.push(pos as u64);
                    dst[pos..pos + p.len()].copy_from_slice(p);
                    pos += p.len();
                    n_pseudo += 1;
                    n_ctgs += 1;
                }
            }
            for p in &junc {
                if p.len() >= k {
                    c_off.push(pos as u64);
                    dst[pos..pos + p.len()].copy_from_slice(p);
                    pos += p.len();
                    n_ctgs += 1;
                }
            }
            c_off.push(pos as u64);
            cbytes = pos;
            ctg_buf_opt = Some(cb);
        }
    }
    drop(pseudo);

    const NSHARDS: usize = 4096;
    const SMASK: usize = NSHARDS - 1;
    let init_tot = if prev_k > 0 && prev_k < k {
        if k >= 100 { est * 90 / 100 } else { est * 115 / 100 }
    } else if est > 0 {
        est * 135 / 100
    } else {
        (reads.bases() / 10).min(480_000_000)
    };
    let init = (init_tot / NSHARDS).max(64);
    let shards_m: Vec<Mutex<Shard<N>>> = (0..NSHARDS).map(|_| Mutex::new(Shard::new(init))).collect();

    // Dead-end L2-resident Bloom inside `add_mercy_with_filter` supersedes the 256 MB GPU Bloom!
    let mut bloom_buf_opt: Option<(GpuBuf, u32)> = None;

    struct EmitCtx<'a, const M: usize> {
        shards: &'a [Mutex<Shard<M>>],
        threads: usize,
        gpu_w: usize,
    }
    extern "C" fn emit_cb<const M: usize>(
        ctx: *mut c_void,
        nb: i32,
        toff: *const u64,
        keys: *const u64,
        vals: *const u32,
        cnt: *const u32,
    ) {
        let c = unsafe { &*(ctx as *const EmitCtx<M>) };
        let nb = nb as usize;
        let toff_s = unsafe { std::slice::from_raw_parts(toff, nb + 1) };
        let cnt_s = unsafe { std::slice::from_raw_parts(cnt, nb) };
        let gw = c.gpu_w;
        let keys_addr = keys as usize;
        let vals_addr = vals as usize;
        const NBUCK: usize = 64;
        const BSHIFT: usize = 6;
        // Scatter GPU batch outputs into 64 shard-groups in parallel, then insert into shards
        let parts: Vec<Vec<Vec<(Km<M>, u16, u8)>>> = par_fold(
            nb,
            1,
            c.threads,
            || (0..NBUCK).map(|_| Vec::new()).collect::<Vec<_>>(),
            |bucks, a, b| {
                for i in a..b {
                    let n = cnt_s[i] as usize;
                    if n == 0 {
                        continue;
                    }
                    let base = toff_s[i] as usize;
                    let kptr = unsafe { (keys_addr as *const u64).add(base * gw) };
                    let vptr = unsafe { (vals_addr as *const u32).add(base) };
                    for j in 0..n {
                        let mut arr = [0u64; M];
                        for w in 0..M {
                            arr[w] = unsafe { *kptr.add(j * gw + w) };
                        }
                        let km = Km::<M>(arr);
                        let v = unsafe { *vptr.add(j) };
                        let cc = (v & 0xFFFF) as u16;
                        let ob = ((v >> 16) & 0xFF) as u8;
                        let h = km.hash();
                        bucks[(h as usize & SMASK) >> BSHIFT].push((km, cc, ob));
                    }
                }
            },
        );
        let mut by_buck: Vec<Vec<Vec<(Km<M>, u16, u8)>>> = (0..NBUCK).map(|_| Vec::new()).collect();
        for tb in parts {
            for (bi, v) in tb.into_iter().enumerate() {
                if !v.is_empty() {
                    by_buck[bi].push(v);
                }
            }
        }
        let by_buck_m: Vec<Mutex<Vec<Vec<(Km<M>, u16, u8)>>>> = by_buck.into_iter().map(Mutex::new).collect();
        par_fold(NBUCK, 1, c.threads, || (), |_, a, b| {
            for bi in a..b {
                let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
                if chunks.is_empty() {
                    continue;
                }
                let s0 = bi << BSHIFT;
                let mut per: Vec<Vec<(Km<M>, u16, u8)>> = (0..64).map(|_| Vec::new()).collect();
                for v in chunks {
                    for (km, cc, ob) in v {
                        let h = km.hash();
                        per[(h as usize & SMASK) - s0].push((km, cc, ob));
                    }
                }
                for (loc, mut ks) in per.into_iter().enumerate() {
                    if ks.is_empty() {
                        continue;
                    }
                    // Sort deterministically by key so shard layout is 100% invariant to thread/GPU scheduling!
                    ks.sort_unstable_by(|x, y| x.0.0.cmp(&y.0.0));
                    let mut sh = c.shards[s0 + loc].lock().unwrap();
                    for (km, cc, ob) in ks {
                        let h = km.hash();
                        if let Some(slot) = sh.find(&km, h) {
                            let cur = sh.cnt_at(slot);
                            let f = (cur | cc) & 0x8000;
                            let rc = (cur & 0x7FFF).saturating_add(cc & 0x7FFF).min(0x3F00);
                            sh.set_cnt(slot, rc | f);
                            sh.or_obs(slot, ob);
                        } else {
                            let slot = sh.insert(&km, h);
                            sh.set_cnt(slot, ((cc & 0x7FFF).min(0x3F00)) | (cc & 0x8000));
                            sh.set_obs(slot, ob);
                        }
                    }
                }
            }
        });
    }

    let mut ctx = EmitCtx::<N> { shards: &shards_m, threads, gpu_w: gpu_w as usize };
    let (mut tp, mut tc) = (0.0f64, 0.0f64);
    let (ctg_ptr, c_off_ptr) = match &ctg_buf_opt {
        Some(cb) => (cb.ptr as *const u8, c_off.as_ptr()),
        None => (std::ptr::null(), std::ptr::null()),
    };
    let (bl_ptr, bl_nblk) = match &mut bloom_buf_opt {
        Some((bb, nb)) => (bb.ptr as *mut u32, *nb),
        None => (std::ptr::null_mut(), 0u32),
    };
    let ok = unsafe {
        bm_gpu_count_run(
            gpu_w,
            k as i32,
            min_count as i32,
            segs.buf.ptr as *const u8,
            segs.rbytes,
            segs.off.as_ptr(),
            segs.lens_buf.ptr as *const u32,
            segs.nsegs,
            ctg_ptr,
            cbytes,
            c_off_ptr,
            n_pseudo,
            n_ctgs,
            1usize << 30, // 1 GiB streaming GPU batches -> lower peak RAM!
            emit_cb::<N>,
            (&mut ctx as *mut EmitCtx<N>) as *mut c_void,
            bl_ptr,
            bl_nblk,
            &mut tp,
            &mut tc,
        )
    };
    drop(segs);
    drop(ctg_buf_opt);
    if ok == 0 {
        return None;
    }

    let shards: Vec<Shard<N>> = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut base = Vec::with_capacity(NSHARDS);
    let mut tot = 0usize;
    for s in &shards {
        base.push(tot);
        tot += s.cap;
    }
    let mut t = FTable { shards, base, total: tot, k, n_extra: 0, mode: crate::table::TableMode::Wide(0), has_adj: false };

    let tj0 = Instant::now();
    let bl_atomic = bloom_buf_opt.as_ref().map(|(bb, nb)| {
        (unsafe { std::slice::from_raw_parts(bb.ptr as *const AtomicU32, (*nb as usize) * 16) }, *nb)
    });
    accept_and_compact_juncs(&mut t, junc, prev_k, min_count, junc_sup, bl_atomic, threads);
    let tj = tj0.elapsed().as_secs_f64();

    let tm0 = Instant::now();
    if mercy {
        let bl_ref = bloom_buf_opt.as_ref().map(|(bb, nb)| {
            (unsafe { std::slice::from_raw_parts(bb.ptr as *const u32, (*nb as usize) * 16) }, *nb)
        });
        add_mercy_bloom(&mut t, reads, bl_ref, threads, mercy_llr_min, mercy_abstain);
    }
    drop(bloom_buf_opt);
    let tm = tm0.elapsed().as_secs_f64();

    eprintln!(
        "[table-gpu k={}] solid {} (min_count {}) [gpu_part={:.2}s gpu_cnt+scatter={:.2}s junc={:.2}s mercy={:.2}s tot={:.2}s]",
        k, t.n_kmers(), min_count, tp, tc, tj, tm, t0.elapsed().as_secs_f64()
    );
    Some(t)
}

#[cfg(not(target_os = "macos"))]
pub fn build_table_gpu<const N: usize>(
    _reads: &Reads,
    _pseudo: Vec<Vec<u8>>,
    _junc: Vec<Vec<u8>>,
    _prev_k: usize,
    _k: usize,
    _min_count: u32,
    _threads: usize,
    _mercy: bool,
    _junc_sup: usize,
    _est: usize,
) -> Option<FTable<N>> {
    None
}

#[cfg(not(target_os = "macos"))]
pub fn build_table_gpu_ex<const N: usize>(
    _reads: &Reads,
    _pseudo: Vec<Vec<u8>>,
    _junc: Vec<Vec<u8>>,
    _prev_k: usize,
    _k: usize,
    _min_count: u32,
    _threads: usize,
    _mercy: bool,
    _junc_sup: usize,
    _est: usize,
    _mercy_llr_min: f64,
    _mercy_abstain: bool,
) -> Option<FTable<N>> {
    None
}


/// Build an exact W=1 FTable<1> on Metal GPU together with its 64-byte blocked Bloom filter
/// (used by ec.rs for 100% bit-exact CPU-parity error correction with L2/SLC miss rejection).
#[cfg(target_os = "macos")]
pub fn build_table_gpu_w1_bloom(
    reads: &Reads,
    k: usize,
    min_count: u32,
    threads: usize,
) -> Option<(FTable<1>, Option<GpuBloom>)> {
    build_table_gpu_w1_impl(reads, k, min_count, threads, true)
}

#[cfg(target_os = "macos")]
pub fn build_table_gpu_w1_nobloom(
    reads: &Reads,
    k: usize,
    min_count: u32,
    threads: usize,
) -> Option<FTable<1>> {
    build_table_gpu_w1_impl(reads, k, min_count, threads, false).map(|(t, _)| t)
}

#[cfg(target_os = "macos")]
fn build_table_gpu_w1_impl(
    reads: &Reads,
    k: usize,
    min_count: u32,
    threads: usize,
    want_bloom: bool,
) -> Option<(FTable<1>, Option<GpuBloom>)> {
    if !available() || k > 31 {
        return None;
    }
    let t0 = Instant::now();
    let segs = pack_reads_for_gpu(reads, k, threads, false)?;
    const NSHARDS: usize = 4096;
    const SMASK: usize = NSHARDS - 1;
    let init_tot = (reads.bases() / 8).min(560_000_000);
    let init = (init_tot / NSHARDS).max(64);
    let shards_m: Vec<Mutex<Shard<1>>> = (0..NSHARDS).map(|_| Mutex::new(Shard::new(init))).collect();

    let mut bloom_buf_opt: Option<(GpuBuf, u32)> = if want_bloom {
        let est_k = (reads.bases() / 9).max(1_000_000);
        let nblk = ((est_k * 20 / 512) as u32).clamp(262_144, 4_194_304); // 16 MB .. 256 MB
        GpuBuf::alloc((nblk as usize) * 64 + 16384).map(|b| (b, nblk))
    } else {
        None
    };

    struct EmitCtx1<'a> {
        shards: &'a [Mutex<Shard<1>>],
        threads: usize,
    }
    extern "C" fn emit_cb1(
        ctx: *mut c_void,
        nb: i32,
        toff: *const u64,
        keys: *const u64,
        vals: *const u32,
        cnt: *const u32,
    ) {
        let c = unsafe { &*(ctx as *const EmitCtx1) };
        let nb = nb as usize;
        let toff_s = unsafe { std::slice::from_raw_parts(toff, nb + 1) };
        let cnt_s = unsafe { std::slice::from_raw_parts(cnt, nb) };
        let keys_addr = keys as usize;
        let vals_addr = vals as usize;
        const NBUCK: usize = 64;
        const BSHIFT: usize = 6;
        let parts: Vec<Vec<Vec<(Km<1>, u16, u8)>>> = par_fold(
            nb,
            1,
            c.threads,
            || (0..NBUCK).map(|_| Vec::new()).collect::<Vec<_>>(),
            |bucks, a, b| {
                for i in a..b {
                    let n = cnt_s[i] as usize;
                    if n == 0 { continue; }
                    let base = toff_s[i] as usize;
                    let kptr = unsafe { (keys_addr as *const u64).add(base) };
                    let vptr = unsafe { (vals_addr as *const u32).add(base) };
                    for j in 0..n {
                        let km = Km::<1>([unsafe { *kptr.add(j) }]);
                        let v = unsafe { *vptr.add(j) };
                        let cc = (v & 0xFFFF) as u16;
                        let ob = ((v >> 16) & 0xFF) as u8;
                        let h = km.hash();
                        bucks[(h as usize & SMASK) >> BSHIFT].push((km, cc, ob));
                    }
                }
            },
        );
        let mut by_buck: Vec<Vec<Vec<(Km<1>, u16, u8)>>> = (0..NBUCK).map(|_| Vec::new()).collect();
        for tb in parts {
            for (bi, v) in tb.into_iter().enumerate() {
                if !v.is_empty() { by_buck[bi].push(v); }
            }
        }
        let by_buck_m: Vec<Mutex<Vec<Vec<(Km<1>, u16, u8)>>>> = by_buck.into_iter().map(Mutex::new).collect();
        par_fold(NBUCK, 1, c.threads, || (), |_, a, b| {
            for bi in a..b {
                let chunks = std::mem::take(&mut *by_buck_m[bi].lock().unwrap());
                if chunks.is_empty() { continue; }
                let s0 = bi << BSHIFT;
                let mut per: Vec<Vec<(Km<1>, u16, u8)>> = (0..64).map(|_| Vec::new()).collect();
                for v in chunks {
                    for (km, cc, ob) in v {
                        let h = km.hash();
                        per[(h as usize & SMASK) - s0].push((km, cc, ob));
                    }
                }
                for (loc, mut ks) in per.into_iter().enumerate() {
                    if ks.is_empty() { continue; }
                    ks.sort_unstable_by(|x, y| x.0.0.cmp(&y.0.0));
                    let mut sh = c.shards[s0 + loc].lock().unwrap();
                    for (km, cc, ob) in ks {
                        let h = km.hash();
                        if let Some(slot) = sh.find(&km, h) {
                            let cur = sh.cnt_at(slot);
                            sh.set_cnt(slot, cur.saturating_add(cc & 0x7FFF).min(0x3F00));
                            sh.or_obs(slot, ob);
                        } else {
                            let slot = sh.insert(&km, h);
                            sh.set_cnt(slot, (cc & 0x7FFF).clamp(1, 0x3F00));
                            sh.set_obs(slot, ob);
                        }
                    }
                }
            }
        });
    }

    let mut ctx = EmitCtx1 { shards: &shards_m, threads };
    let (mut tp, mut tc) = (0.0f64, 0.0f64);
    let (bl_ptr, bl_nblk) = match &mut bloom_buf_opt {
        Some((bb, nb)) => (bb.ptr as *mut u32, *nb),
        None => (std::ptr::null_mut(), 0u32),
    };
    let ok = unsafe {
        bm_gpu_count_run(
            1,
            k as i32,
            min_count as i32,
            segs.buf.ptr as *const u8,
            segs.rbytes,
            segs.off.as_ptr(),
            segs.lens_buf.ptr as *const u32,
            segs.nsegs,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            0,
            1usize << 30,
            emit_cb1,
            (&mut ctx as *mut EmitCtx1) as *mut c_void,
            bl_ptr,
            bl_nblk,
            &mut tp,
            &mut tc,
        )
    };
    drop(segs);
    if ok == 0 {
        return None;
    }
    let shards: Vec<Shard<1>> = shards_m.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut base = Vec::with_capacity(NSHARDS);
    let mut tot = 0usize;
    for s in &shards {
        base.push(tot);
        tot += s.cap;
    }
    let t = FTable { shards, base, total: tot, k, n_extra: 0, mode: crate::table::TableMode::Wide(0), has_adj: false };
    eprintln!(
        "[table-gpu k={}] solid {} (min_count {}) [gpu_part={:.2}s gpu_cnt+scatter={:.2}s tot={:.2}s]",
        k, t.n_kmers(), min_count, tp, tc, t0.elapsed().as_secs_f64()
    );
    let bl = bloom_buf_opt.map(|(buf, nblk)| GpuBloom { buf, nblk });
    Some((t, bl))
}

#[cfg(not(target_os = "macos"))]
pub fn build_table_gpu_w1_nobloom(_reads: &Reads, _k: usize, _min_count: u32, _threads: usize) -> Option<FTable<1>> {
    None
}

#[cfg(not(target_os = "macos"))]
pub fn build_table_gpu_w1_bloom(
    _reads: &Reads,
    _k: usize,
    _min_count: u32,
    _threads: usize,
) -> Option<(FTable<1>, Option<GpuBloom>)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_test_reads(seqs: &[&[u8]]) -> Reads {
        let mut seq = Vec::new();
        let mut off = Vec::new();
        let mut lens = Vec::new();
        let mut nb = 0usize;
        for &s in seqs {
            off.push(nb as u64);
            for &b in s {
                if nb & 31 == 0 { seq.push(0u64); }
                if b <= 3 {
                    *seq.last_mut().unwrap() |= (b as u64) << (2 * (nb & 31));
                }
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
    fn test_gpu_count_and_ec_undo_parity() {
        if !available() {
            return;
        }
        let mut gen = vec![0u8; 300];
        let mut st: u64 = 0x1234_5678_abcd_ef01;
        for b in gen.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = ((st >> 60) & 3) as u8;
        }
        let mut seqs: Vec<Vec<u8>> = Vec::new();
        for _ in 0..8 {
            seqs.push(gen[0..150].to_vec());
            seqs.push(gen[60..210].to_vec());
        }
        let mut err = gen[0..150].to_vec();
        err[75] = (err[75] + 1) & 3;
        seqs.push(err);
        seqs.push(gen[60..210].to_vec());

        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        let mut reads = pack_test_reads(&refs);
        let orig_seq = reads.seq.clone();
        let orig_nmask = reads.nmask.clone();

        // 1. GPU count matches CPU count at k=27 and k=63
        let t_cpu = crate::table::build_table::<1>(&reads, Vec::new(), Vec::new(), &[], 27, 27, 2, 2, false, 2, 0);
        let t_gpu = build_table_gpu::<1>(&reads, Vec::new(), Vec::new(), 27, 27, 2, 2, false, 2, 0).unwrap();
        assert_eq!(t_gpu.n_kmers(), t_cpu.n_kmers(), "GPU vs CPU k=27 solid k-mer count mismatch");

        let mut t_cpu2 = crate::table::build_table::<2>(&reads, Vec::new(), Vec::new(), &[], 63, 63, 2, 2, false, 2, 0);
        let mut t_gpu2 = build_table_gpu::<2>(&reads, Vec::new(), Vec::new(), 63, 63, 2, 2, false, 2, 0).unwrap();
        assert_eq!(t_gpu2.n_kmers(), t_cpu2.n_kmers(), "GPU vs CPU k=63 solid k-mer count mismatch");
        let u_cpu2 = crate::unitig::build_unitigs::<2>(&mut t_cpu2, 2, false);
        let u_gpu2 = crate::unitig::build_unitigs::<2>(&mut t_gpu2, 2, false);
        assert_eq!(u_gpu2.unitigs.len(), u_cpu2.unitigs.len(), "GPU vs CPU k=63 unitig count mismatch");
        assert_eq!(u_gpu2.unitigs[0].seq, u_cpu2.unitigs[0].seq, "GPU vs CPU k=63 unitig seq mismatch");

        let t_cpu3 = crate::table::build_table::<3>(&reads, Vec::new(), Vec::new(), &[], 89, 89, 2, 2, true, 2, 0);
        let t_gpu3 = build_table_gpu::<3>(&reads, Vec::new(), Vec::new(), 89, 89, 2, 2, true, 2, 0).unwrap();
        assert_eq!(t_gpu3.n_kmers(), t_cpu3.n_kmers(), "GPU vs CPU k=89 (N=3, W=4 Bloom mercy) mismatch");

        let mut t_cpu4 = crate::table::build_table::<4>(&reads, Vec::new(), Vec::new(), &[], 119, 119, 2, 2, false, 2, 0);
        let mut t_gpu4 = build_table_gpu::<4>(&reads, Vec::new(), Vec::new(), 119, 119, 2, 2, false, 2, 0).unwrap();
        assert_eq!(t_gpu4.n_kmers(), t_cpu4.n_kmers(), "GPU vs CPU k=119 solid k-mer count mismatch");
        let u_cpu4 = crate::unitig::build_unitigs::<4>(&mut t_cpu4, 2, false);
        let u_gpu4 = crate::unitig::build_unitigs::<4>(&mut t_gpu4, 2, false);
        assert_eq!(u_gpu4.unitigs.len(), u_cpu4.unitigs.len(), "GPU vs CPU k=119 unitig count mismatch");
        assert_eq!(u_gpu4.unitigs[0].seq, u_cpu4.unitigs[0].seq, "GPU vs CPU k=119 unitig seq mismatch");

        // 1b. GPU 1-read-supported junction acceptance matches CPU build_table EXACTLY!
        let mut jseq = gen[180..295].to_vec(); // 115 bp spanning uncovered tail; add 1 read covering [180..295]
        let mut seqs_j = seqs.clone();
        seqs_j.push(jseq.clone());
        seqs_j.push(gen[0..150].to_vec());
        let refs_j: Vec<&[u8]> = seqs_j.iter().map(|v| v.as_slice()).collect();
        let reads_j = pack_test_reads(&refs_j);
        let tj_cpu = crate::table::build_table::<2>(&reads_j, vec![gen[0..210].to_vec()], vec![jseq.clone()], &[], 27, 63, 2, 2, false, 2, 0);
        let tj_gpu = build_table_gpu::<2>(&reads_j, vec![gen[0..210].to_vec()], vec![jseq.clone()], 27, 63, 2, 2, false, 2, 0).unwrap();
        assert_eq!(tj_gpu.n_kmers(), tj_cpu.n_kmers(), "GPU vs CPU k=63 1-read junction parity mismatch");
        let _ = &mut jseq;

        // 2. GPU-Bloom exact EC matches CPU EC bit-for-bit AND undo restores exact raw reads!
        let mut reads_cpu = pack_test_reads(&refs);
        let _u_cpu = crate::ec::correct_reads(&mut reads_cpu, 19, 1, true, 2, false, false);
        let undo = crate::ec::correct_reads(&mut reads, 19, 1, true, 2, false, true);
        assert_eq!(reads.seq, reads_cpu.seq, "GPU-Bloom EC seq must match CPU EC bit-for-bit");
        assert_eq!(reads.nmask, reads_cpu.nmask, "GPU-Bloom EC nmask must match CPU EC bit-for-bit");
        assert_ne!(reads.seq, orig_seq, "EC should fix the single-base error");
        reads.apply_undo(&undo);
        assert_eq!(reads.seq, orig_seq, "GPU-Bloom EC undo must restore bit-exact seq");
        assert_eq!(reads.nmask, orig_nmask, "GPU-Bloom EC undo must restore bit-exact nmask");
    }

    #[test]
    fn test_gpu_equals_cpu_mini_meta_6g() {
        if !available() {
            return;
        }
        // Run full end-to-end --cpu vs Metal GPU on Ladder v0 mini_meta_6g (>80 Mbp, GPU active!)
        // and assert bit-identical contigs.fa SHA-256!
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let r1 = manifest_dir.join("../../../hot_nvme/ladder/asm/L0/mini_meta_6g/R1.fq");
        let r2 = manifest_dir.join("../../../hot_nvme/ladder/asm/L0/mini_meta_6g/R2.fq");
        if !r1.exists() || !r2.exists() {
            return;
        }
        let bin = manifest_dir.join("target/release/bm-graph");
        if !bin.exists() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("bm_graph_gpu_cpu_eq_{}", std::process::id()));
        let d_gpu = tmp.join("gpu");
        let d_cpu = tmp.join("cpu");
        let _ = std::fs::create_dir_all(&d_gpu);
        let _ = std::fs::create_dir_all(&d_cpu);
        let pair = format!("{},{}", r1.display(), r2.display());
        let st_g = std::process::Command::new(&bin)
            .args(["--out", d_gpu.to_str().unwrap(), "--threads", "4", "--bubble-lrt", "--pairs", &pair])
            .output()
            .expect("run bm-graph GPU");
        assert!(st_g.status.success(), "GPU run failed: {}", String::from_utf8_lossy(&st_g.stderr));
        let st_c = std::process::Command::new(&bin)
            .args(["--cpu", "--out", d_cpu.to_str().unwrap(), "--threads", "4", "--bubble-lrt", "--pairs", &pair])
            .output()
            .expect("run bm-graph CPU");
        assert!(st_c.status.success(), "CPU run failed: {}", String::from_utf8_lossy(&st_c.stderr));
        let fa_g = std::fs::read(d_gpu.join("contigs.fa")).expect("read gpu contigs.fa");
        let fa_c = std::fs::read(d_cpu.join("contigs.fa")).expect("read cpu contigs.fa");
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(fa_g.len(), fa_c.len(), "GPU vs CPU contigs.fa length mismatch on mini_meta_6g");
        assert!(fa_g == fa_c, "GPU vs CPU contigs.fa bytes differ on mini_meta_6g (len {} vs {})", fa_g.len(), fa_c.len());
    }
}
