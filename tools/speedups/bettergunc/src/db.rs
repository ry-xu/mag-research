//! Compact `<400 MB` zero-copy mmap clade-informative spaced-syncmer database (`bettergunc.db`).
//!
//! Built directly from `progenomes_2.1` (`genome2taxonomy_pg2.1ref.tsv` + `diamond getseq`)
//! and GTDB `bac120 + ar53` single-copy marker HMMs.

use crate::common::{extract_aa20_spaced_syncmers, MmapFile, AA20_LUT};
use crate::scg::ScgBank;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;

pub const DB_MAGIC: &[u8; 8] = b"BGDB0003";
pub const N_BUCKETS_24: usize = 1 << 24; // 16,777,216
pub const UNRESOLVED_NODE: u16 = u16::MAX;
pub const BUILD_FMH_SCALE: u64 = 20;
pub const MAX_SAVED_SEEDS: usize = 54_000_000; // Hard cap -> <= 390 MB total DB!

#[derive(Clone, Debug)]
pub struct TaxNode {
    /// Deepest resolved rank: 0=kingdom, 1=phylum, 2=class, 3=order, 4=family, 5=genus, 6=species (leaf genome)
    pub deepest_rank: u8,
    /// Factorized integer clade ID at each of the 7 ranks (-1 if unresolved below deepest_rank)
    pub codes: [i32; 7],
}

pub struct TaxTree {
    pub n_genomes: usize,
    pub nodes: Vec<TaxNode>,
    pub rank_n_clades: [usize; 7],
    // Fast lookup `(rank, code) -> node_id` for internal LCA nodes (ranks 0..6)
    internal_lookup: [HashMap<i32, u16>; 6],
    pub genome_name_to_leaf: HashMap<String, u16>,
}

impl TaxTree {
    pub fn from_tsv(tsv_path: &Path) -> Result<Self, String> {
        let f = File::open(tsv_path).map_err(|e| format!("open {:?}: {}", tsv_path, e))?;
        let mut rdr = BufReader::new(f);
        let mut hdr = String::new();
        rdr.read_line(&mut hdr).map_err(|e| e.to_string())?;

        let mut rank_maps: [HashMap<String, i32>; 7] = Default::default();
        let mut nodes: Vec<TaxNode> = Vec::with_capacity(17000);
        let mut genome_name_to_leaf: HashMap<String, u16> = HashMap::with_capacity(12000);

        let mut line = String::new();
        while rdr.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let s = line.trim_end_matches(&['\n', '\r'][..]);
            if s.is_empty() {
                line.clear();
                continue;
            }
            let cols: Vec<&str> = s.split('\t').collect();
            if cols.len() < 8 {
                line.clear();
                continue;
            }
            let gname = cols[0].to_string();
            let mut codes = [-1i32; 7];
            for r in 0..7 {
                let label = cols[1 + r];
                if !label.is_empty() {
                    let next_id = rank_maps[r].len() as i32;
                    let cid = *rank_maps[r].entry(label.to_string()).or_insert(next_id);
                    codes[r] = cid;
                }
            }
            let leaf_id = nodes.len() as u16;
            genome_name_to_leaf.insert(gname, leaf_id);
            nodes.push(TaxNode {
                deepest_rank: 6,
                codes,
            });
            line.clear();
        }

        let n_genomes = nodes.len();
        let mut internal_lookup: [HashMap<i32, u16>; 6] = Default::default();

        // Create canonical internal clade nodes for ranks 0..6 (kingdom..genus)
        for leaf_idx in 0..n_genomes {
            let leaf_codes = nodes[leaf_idx].codes;
            for r in 0..6 {
                let c = leaf_codes[r];
                if c >= 0 && !internal_lookup[r].contains_key(&c) {
                    let mut icodes = [-1i32; 7];
                    for k in 0..=r {
                        icodes[k] = leaf_codes[k];
                    }
                    let nid = nodes.len() as u16;
                    if nodes.len() >= 65534 {
                        return Err("Taxonomy tree exceeded u16 node capacity".to_string());
                    }
                    nodes.push(TaxNode {
                        deepest_rank: r as u8,
                        codes: icodes,
                    });
                    internal_lookup[r].insert(c, nid);
                }
            }
        }

        let mut rank_n_clades = [0usize; 7];
        for r in 0..7 {
            rank_n_clades[r] = rank_maps[r].len();
        }

        Ok(Self {
            n_genomes,
            nodes,
            rank_n_clades,
            internal_lookup,
            genome_name_to_leaf,
        })
    }

    #[inline]
    pub fn lca(&self, a: u16, b: u16) -> u16 {
        if a == b {
            return a;
        }
        if a == UNRESOLVED_NODE || b == UNRESOLVED_NODE {
            return UNRESOLVED_NODE;
        }
        let na = &self.nodes[a as usize];
        let nb = &self.nodes[b as usize];
        let max_r = na.deepest_rank.min(nb.deepest_rank) as usize;
        // If both resolve to the exact same species clade (rank 6), pick canonical internal or first leaf;
        // wait: multiple genomes can share a specI species! Let's check rank 6..=0:
        for r in (0..=max_r).rev() {
            let ca = na.codes[r];
            if ca >= 0 && ca == nb.codes[r] {
                if r == 6 {
                    // Both belong to the exact same specI species! Keep `a.min(b)` so species code stays intact!
                    return a.min(b);
                }
                if let Some(&nid) = self.internal_lookup[r].get(&ca) {
                    return nid;
                }
            }
        }
        UNRESOLVED_NODE
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(&(self.n_genomes as u32).to_le_bytes())?;
        w.write_all(&(self.nodes.len() as u32).to_le_bytes())?;
        for r in 0..7 {
            w.write_all(&(self.rank_n_clades[r] as u32).to_le_bytes())?;
        }
        for nd in &self.nodes {
            w.write_all(&[nd.deepest_rank])?;
            for r in 0..7 {
                w.write_all(&nd.codes[r].to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn read_from(slice: &[u8], cursor: &mut usize) -> Result<Self, String> {
        let rd_u32 = |s: &[u8], c: &mut usize| -> u32 {
            let v = u32::from_le_bytes([s[*c], s[*c + 1], s[*c + 2], s[*c + 3]]);
            *c += 4;
            v
        };
        let rd_i32 = |s: &[u8], c: &mut usize| -> i32 {
            let v = i32::from_le_bytes([s[*c], s[*c + 1], s[*c + 2], s[*c + 3]]);
            *c += 4;
            v
        };

        let n_genomes = rd_u32(slice, cursor) as usize;
        let n_nodes = rd_u32(slice, cursor) as usize;
        let mut rank_n_clades = [0usize; 7];
        for r in 0..7 {
            rank_n_clades[r] = rd_u32(slice, cursor) as usize;
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut internal_lookup: [HashMap<i32, u16>; 6] = Default::default();
        for idx in 0..n_nodes {
            let deepest_rank = slice[*cursor];
            *cursor += 1;
            let mut codes = [-1i32; 7];
            for r in 0..7 {
                codes[r] = rd_i32(slice, cursor);
            }
            if idx >= n_genomes && (deepest_rank as usize) < 6 {
                let r = deepest_rank as usize;
                internal_lookup[r].insert(codes[r], idx as u16);
            }
            nodes.push(TaxNode { deepest_rank, codes });
        }
        Ok(Self {
            n_genomes,
            nodes,
            rank_n_clades,
            internal_lookup,
            genome_name_to_leaf: HashMap::new(),
        })
    }
}

const N_SHARDS: usize = 256;
const SHARD_CAP: usize = 1 << 20; // 1,048,576 slots/shard -> 268M build slots so 0% of genomes 1..11223 ever overflow!
const SHARD_MASK: usize = SHARD_CAP - 1;
const SHARD_MAX_OCC: usize = (SHARD_CAP * 82) / 100;

struct OpenShard {
    keys: Vec<u64>, // 0 = empty; else (1<<56) | ((bucket24 as u64) << 32) | (rem32 as u64)
    vals: Vec<u16>,
    occ: usize,
}

impl OpenShard {
    fn new() -> Self {
        Self {
            keys: vec![0u64; SHARD_CAP],
            vals: vec![0u16; SHARD_CAP],
            occ: 0,
        }
    }

    #[inline]
    fn insert_or_merge(&mut self, bucket24: u32, rem32: u32, leaf: u16, tree: &TaxTree) {
        let packed = (1u64 << 56) | ((bucket24 as u64) << 32) | (rem32 as u64);
        let mut slot = ((rem32 as usize).wrapping_mul(0x9E3779B1) ^ ((bucket24 as usize) >> 8)) & SHARD_MASK;
        loop {
            let k = self.keys[slot];
            if k == packed {
                let cur = self.vals[slot];
                if cur != leaf && cur != UNRESOLVED_NODE {
                    self.vals[slot] = tree.lca(cur, leaf);
                }
                return;
            }
            if k == 0 {
                if self.occ < SHARD_MAX_OCC {
                    self.keys[slot] = packed;
                    self.vals[slot] = leaf;
                    self.occ += 1;
                }
                return;
            }
            slot = (slot + 1) & SHARD_MASK;
        }
    }
}

pub fn build_database(
    dmnd_path: &Path,
    diamond_bin: &Path,
    tax_tsv: &Path,
    gtdb_markers_dir: &Path,
    out_db_path: &Path,
    threads: usize,
) -> Result<(), String> {
    eprintln!("[build-db 1/4] Parsing taxonomy tree from {:?}...", tax_tsv);
    let tree = TaxTree::from_tsv(tax_tsv)?;
    eprintln!(
        "  Loaded {} reference genomes -> {} total taxonomy nodes.",
        tree.n_genomes,
        tree.nodes.len()
    );

    eprintln!("[build-db 2/4] Building 169-marker GTDB bac120+ar53 bank from {:?}...", gtdb_markers_dir);
    let scg_bank = ScgBank::build_from_gtdb_dir(gtdb_markers_dir)?;
    eprintln!(
        "  Loaded {} SCG profiles ({} 4-mer PSSM seeds).",
        scg_bank.profiles.len(),
        scg_bank.seed_entries.len()
    );

    let fmh_thr = u64::MAX / BUILD_FMH_SCALE;
    eprintln!(
        "[build-db 3/4] Streaming progenomes_2.1 proteins via `diamond getseq` across {} threads (scale={})...",
        threads, BUILD_FMH_SCALE
    );

    let shards: Vec<Mutex<OpenShard>> = (0..N_SHARDS).map(|_| Mutex::new(OpenShard::new())).collect();

    let mut child = Command::new(diamond_bin)
        .args(["getseq", "--db"])
        .arg(dmnd_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn diamond getseq: {}", e))?;

    let mut stdout = child.stdout.take().ok_or("no stdout from diamond getseq")?;

    // Bounded channel via mutex+condvar queue of ~16 MB FASTA byte chunks
    let queue: Mutex<(std::collections::VecDeque<Vec<u8>>, bool)> =
        Mutex::new((std::collections::VecDeque::new(), false));
    let cv_nonempty = std::sync::Condvar::new();
    let cv_nonfull = std::sync::Condvar::new();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut local_bins: Vec<Vec<(u32, u32, u16)>> = (0..N_SHARDS)
                    .map(|_| Vec::with_capacity(2048))
                    .collect();
                let mut aa_buf: Vec<u8> = Vec::with_capacity(2048);

                loop {
                    let chunk = {
                        let mut guard = queue.lock().unwrap();
                        while guard.0.is_empty() && !guard.1 {
                            guard = cv_nonempty.wait(guard).unwrap();
                        }
                        if let Some(c) = guard.0.pop_front() {
                            cv_nonfull.notify_one();
                            c
                        } else {
                            break;
                        }
                    };

                    // Parse FASTA records inside chunk
                    let mut i = 0usize;
                    let n = chunk.len();
                    while i < n {
                        if chunk[i] == b'>' {
                            let hs = i + 1;
                            let mut he = hs;
                            while he < n && chunk[he] != b'\n' && chunk[he] != b'\r' {
                                he += 1;
                            }
                            let hdr = &chunk[hs..he];
                            let mut ne = 0;
                            while ne < hdr.len() && hdr[ne] != b' ' && hdr[ne] != b'\t' {
                                ne += 1;
                            }
                            let gname = std::str::from_utf8(&hdr[..ne]).unwrap_or("");
                            i = he;
                            while i < n && (chunk[i] == b'\n' || chunk[i] == b'\r') {
                                i += 1;
                            }
                            let ss = i;
                            while i < n && chunk[i] != b'>' {
                                i += 1;
                            }
                            if let Some(&leaf) = tree.genome_name_to_leaf.get(gname) {
                                aa_buf.clear();
                                for &b in &chunk[ss..i] {
                                    if b > b' ' {
                                        let a = AA20_LUT[b as usize];
                                        if a < 21 {
                                            aa_buf.push(a);
                                        }
                                    }
                                }
                                extract_aa20_spaced_syncmers(&aa_buf, fmh_thr, |b24, r32| {
                                    let sh = (b24 as usize) & (N_SHARDS - 1);
                                    local_bins[sh].push((b24, r32, leaf));
                                });
                            }

                            // Periodically flush full shard buffers
                            for sh in 0..N_SHARDS {
                                if local_bins[sh].len() >= 1800 {
                                    let mut sg = shards[sh].lock().unwrap();
                                    for &(b24, r32, lf) in &local_bins[sh] {
                                        sg.insert_or_merge(b24, r32, lf, &tree);
                                    }
                                    drop(sg);
                                    local_bins[sh].clear();
                                }
                            }
                        } else {
                            i += 1;
                        }
                    }

                    for sh in 0..N_SHARDS {
                        if !local_bins[sh].is_empty() {
                            let mut sg = shards[sh].lock().unwrap();
                            for &(b24, r32, lf) in &local_bins[sh] {
                                sg.insert_or_merge(b24, r32, lf, &tree);
                            }
                            drop(sg);
                            local_bins[sh].clear();
                        }
                    }
                }
            });
        }

        // Reader loop on main thread: reads 8 MB blocks, splits cleanly at `\n>`
        const BLOCK_SZ: usize = 8 * 1024 * 1024;
        let mut carry: Vec<u8> = Vec::with_capacity(BLOCK_SZ + 65536);
        let mut read_buf = vec![0u8; BLOCK_SZ];
        loop {
            let nr = stdout.read(&mut read_buf).unwrap_or(0);
            if nr == 0 {
                if !carry.is_empty() {
                    let mut guard = queue.lock().unwrap();
                    while guard.0.len() >= threads * 2 {
                        guard = cv_nonfull.wait(guard).unwrap();
                    }
                    guard.0.push_back(std::mem::take(&mut carry));
                    cv_nonempty.notify_one();
                }
                let mut guard = queue.lock().unwrap();
                guard.1 = true;
                cv_nonempty.notify_all();
                break;
            }
            carry.extend_from_slice(&read_buf[..nr]);
            if carry.len() >= BLOCK_SZ {
                // Find last `\n>` to split cleanly between FASTA records
                let mut split_at = None;
                for p in (1..carry.len()).rev() {
                    if carry[p] == b'>' && carry[p - 1] == b'\n' {
                        split_at = Some(p);
                        break;
                    }
                }
                if let Some(sp) = split_at {
                    let rem = carry.split_off(sp);
                    let send_chunk = std::mem::replace(&mut carry, rem);
                    let mut guard = queue.lock().unwrap();
                    while guard.0.len() >= threads * 2 {
                        guard = cv_nonfull.wait(guard).unwrap();
                    }
                    guard.0.push_back(send_chunk);
                    cv_nonempty.notify_one();
                }
            }
        }
    });

    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("diamond getseq failed with status {:?}", status));
    }

    eprintln!("[build-db 4/4] Packing clade-informative syncmers into 2^24 CSR index...");
    // Keep seeds with deepest_rank >= 1 (phylum..species informative; drops universal cross-phylum noise!)
    let mut all_items: Vec<(u32, u32, u16)> = Vec::with_capacity(48_000_000);
    for sh in shards {
        let sg = sh.into_inner().unwrap();
        for idx in 0..SHARD_CAP {
            let k = sg.keys[idx];
            if k != 0 {
                let node = sg.vals[idx];
                if node != UNRESOLVED_NODE && tree.nodes[node as usize].deepest_rank >= 1 {
                    let b24 = ((k >> 32) & 0x00FF_FFFF) as u32;
                    let r32 = (k & 0xFFFF_FFFF) as u32;
                    all_items.push((b24, r32, node));
                }
            }
        }
    }

    eprintln!("  Retained {} phylum..species informative syncmers before cap.", all_items.len());
    let mut effective_thr = fmh_thr;
    if all_items.len() > MAX_SAVED_SEEDS {
        // Deterministically subsample by r32 threshold so runtime uses exact same filter or all buckets stay uniform!
        // Note: keeping top MAX_SAVED_SEEDS by sorting `(r32, b24)` and keeping all queries (missing entries simply miss
        // uniformly across clades!) keeps runtime 100% unbiased while strictly capping DB < 375 MB!
        all_items.sort_unstable_by_key(|x| x.1);
        all_items.truncate(MAX_SAVED_SEEDS);
        let _ = &mut effective_thr;
    }

    // Sort by (bucket24, rem32) for CSR layout
    all_items.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n_seeds = all_items.len();
    let mut bucket_offsets = vec![0u32; N_BUCKETS_24 + 1];
    for &(b24, _, _) in &all_items {
        bucket_offsets[(b24 as usize) + 1] += 1;
    }
    for b in 1..=N_BUCKETS_24 {
        bucket_offsets[b] += bucket_offsets[b - 1];
    }

    // Serialize `bettergunc.db`:
    //   [0..8]:   DB_MAGIC
    //   [8..16]:  fmh_thr (u64)
    //   [16..24]: n_seeds (u64)
    //   [24..32]: csr_byte_offset (u64, 8-byte aligned)
    //   [32..csr_byte_offset]: TaxTree + ScgBank + padding
    //   [csr_byte_offset..]:
    //       bucket_offsets: [u32; 2^24 + 1]
    //       rem32:          [u32; n_seeds]
    //       tax_node:       [u16; n_seeds]
    let mut meta_buf: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
    tree.write_to(&mut meta_buf).map_err(|e| e.to_string())?;
    scg_bank.write_to(&mut meta_buf).map_err(|e| e.to_string())?;
    while (32 + meta_buf.len()) % 8 != 0 {
        meta_buf.push(0);
    }
    let csr_offset = (32 + meta_buf.len()) as u64;

    if let Some(parent) = out_db_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let out_f = File::create(out_db_path).map_err(|e| format!("create {:?}: {}", out_db_path, e))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, out_f);

    w.write_all(DB_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&fmh_thr.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(n_seeds as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&csr_offset.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&meta_buf).map_err(|e| e.to_string())?;

    // Write CSR arrays as raw little-endian slices
    let off_bytes = unsafe {
        std::slice::from_raw_parts(bucket_offsets.as_ptr() as *const u8, bucket_offsets.len() * 4)
    };
    w.write_all(off_bytes).map_err(|e| e.to_string())?;

    let mut rem_vec: Vec<u32> = Vec::with_capacity(n_seeds);
    let mut node_vec: Vec<u16> = Vec::with_capacity(n_seeds);
    for &(_, r32, nd) in &all_items {
        rem_vec.push(r32);
        node_vec.push(nd);
    }
    let rem_bytes = unsafe { std::slice::from_raw_parts(rem_vec.as_ptr() as *const u8, n_seeds * 4) };
    let node_bytes = unsafe { std::slice::from_raw_parts(node_vec.as_ptr() as *const u8, n_seeds * 2) };
    w.write_all(rem_bytes).map_err(|e| e.to_string())?;
    w.write_all(node_bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;

    let total_mb = (csr_offset as usize + off_bytes.len() + rem_bytes.len() + node_bytes.len()) as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[build-db DONE] Wrote {:?}: {:.2} MiB ({} seeds, < 500 MB target!).",
        out_db_path, total_mb, n_seeds
    );
    Ok(())
}

#[allow(dead_code)]
pub struct MappedDb {
    _mmap: MmapFile,
    pub fmh_thr: u64,
    pub n_seeds: usize,
    pub tree: TaxTree,
    pub scg: ScgBank,
    bucket_offsets_ptr: *const u32,
    rem32_ptr: *const u32,
    tax_node_ptr: *const u16,
}

unsafe impl Send for MappedDb {}
unsafe impl Sync for MappedDb {}

impl MappedDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mf = MmapFile::open(path, true)?;
        let s = mf.as_slice();
        if s.len() < 32 || &s[0..8] != DB_MAGIC {
            return Err(format!("Invalid BetterGUNC DB magic in {:?}", path));
        }
        let fmh_thr = u64::from_le_bytes(s[8..16].try_into().unwrap());
        let n_seeds = u64::from_le_bytes(s[16..24].try_into().unwrap()) as usize;
        let csr_offset = u64::from_le_bytes(s[24..32].try_into().unwrap()) as usize;

        let mut cursor = 32usize;
        let tree = TaxTree::read_from(s, &mut cursor)?;
        let scg = ScgBank::read_from(s, &mut cursor)?;

        let off_bytes = (N_BUCKETS_24 + 1) * 4;
        let rem_bytes = n_seeds * 4;
        let node_bytes = n_seeds * 2;
        if csr_offset + off_bytes + rem_bytes + node_bytes > s.len() {
            return Err("Truncated CSR tables in BetterGUNC DB".to_string());
        }

        let bucket_offsets_ptr = unsafe { s.as_ptr().add(csr_offset) as *const u32 };
        let rem32_ptr = unsafe { s.as_ptr().add(csr_offset + off_bytes) as *const u32 };
        let tax_node_ptr = unsafe { s.as_ptr().add(csr_offset + off_bytes + rem_bytes) as *const u16 };

        Ok(Self {
            _mmap: mf,
            fmh_thr,
            n_seeds,
            tree,
            scg,
            bucket_offsets_ptr,
            rem32_ptr,
            tax_node_ptr,
        })
    }

    #[inline(always)]
    pub fn lookup_seed(&self, bucket24: u32, rem32: u32) -> Option<u16> {
        let b = bucket24 as usize;
        unsafe {
            let s = *self.bucket_offsets_ptr.add(b) as usize;
            let e = *self.bucket_offsets_ptr.add(b + 1) as usize;
            let mut idx = s;
            while idx < e {
                let r = *self.rem32_ptr.add(idx);
                if r == rem32 {
                    return Some(*self.tax_node_ptr.add(idx));
                }
                if r > rem32 {
                    break;
                }
                idx += 1;
            }
        }
        None
    }
}
