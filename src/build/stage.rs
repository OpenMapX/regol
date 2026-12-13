//! In-memory staging and parallel OSM reference/geometry resolution.
use super::{
    BuildOptions, BuildReport,
    compact_nodes::hash_xy,
    dictionary::{Dictionary, is_countable_word},
    signed,
    spill::{BitRank, BudgetExceeded, MemoryBudget},
    strings::{
        AREA_KEY_AREA, AREA_KEY_NONE, AREA_KEY_TYPE, AVAL_NO, AVAL_TYPE, AVAL_YES, StrMeta,
        StringPool, matches_area_rule,
    },
    varint, worker_count,
};
#[cfg(test)]
use super::{Tags, object_id};
use anyhow::{Result, ensure};
use std::sync::{
    OnceLock,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

const NODE_TAGGED: u8 = 1 << 0;
const NODE_SHARED_XY: u8 = 1 << 1;
const NODE_REL_MEMBER: u8 = 1 << 2;
const NODE_USED_BY_WAY: u8 = 1 << 3;
const NODE_IS_FEATURE: u8 = 1 << 4;
const NODE_WAY_LINK: u8 = 1 << 5;

#[derive(Clone, Copy)]
pub(super) struct RawNode {
    pub id: i64,
    pub x: i32,
    pub y: i32,
}

impl RawNode {
    pub(super) const SIZE: usize = 16;

    #[inline]
    pub(super) fn encode(&self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.id.to_le_bytes());
        dst[8..12].copy_from_slice(&self.x.to_le_bytes());
        dst[12..16].copy_from_slice(&self.y.to_le_bytes());
    }

    #[inline]
    pub(super) fn decode(src: &[u8]) -> Self {
        Self {
            id: i64::from_le_bytes(src[0..8].try_into().unwrap()),
            x: i32::from_le_bytes(src[8..12].try_into().unwrap()),
            y: i32::from_le_bytes(src[12..16].try_into().unwrap()),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RawTaggedNode {
    pub id: i64,
    pub tag_start: usize,
    pub tag_len: u32,
}

#[derive(Clone, Copy)]
pub(super) struct RawWay {
    pub id: i64,
    pub tag_start: usize,
    pub ref_start: usize,
    pub tag_len: u32,
    pub ref_len: u32,
}

#[derive(Clone, Copy)]
pub(super) struct RawRelation {
    pub id: i64,
    pub tag_start: usize,
    pub mem_start: usize,
    pub tag_len: u32,
    pub mem_len: u32,
}

#[derive(Clone, Copy)]
pub(super) struct RawMember {
    pub child_id: i64,
    pub role: u32,
    pub kind: u8,
}

/// Per-worker staging buffer collected during parallel PBF decoding.
pub(super) struct WorkerStage {
    pub strings: StringPool,
    pub freqs: Vec<(u64, u64)>,
    pub countable: Vec<bool>,
    pub node_chunks: Vec<(usize, bool, Vec<RawNode>)>,
    pub tagged_nodes: Vec<RawTaggedNode>,
    pub ways: Vec<RawWay>,
    pub way_refs: Vec<i64>,
    pub relations: Vec<RawRelation>,
    pub rel_members: Vec<RawMember>,
    pub tags: Vec<(u32, u32)>,
    accounted_bytes: u64,
}

impl WorkerStage {
    pub(super) fn new() -> Self {
        Self {
            strings: StringPool::new(),
            freqs: Vec::new(),
            countable: Vec::new(),
            node_chunks: Vec::new(),
            tagged_nodes: Vec::new(),
            ways: Vec::new(),
            way_refs: Vec::new(),
            relations: Vec::new(),
            rel_members: Vec::new(),
            tags: Vec::new(),
            accounted_bytes: 0,
        }
    }

    #[inline]
    pub(super) fn next_tag_offset(&self) -> usize {
        self.tags.len()
    }

    #[inline]
    pub(super) fn intern(&mut self, s: &str) -> u32 {
        let (id, is_new) = self.strings.intern_ex(s);
        if is_new {
            self.freqs.push((0, 0));
            self.countable.push(is_countable_word(s));
        }
        id
    }

    #[inline]
    pub(super) fn count(&mut self, id: u32, is_key: bool) {
        let i = id as usize;
        if self.countable[i] {
            let entry = &mut self.freqs[i];
            entry.0 += u64::from(is_key);
            entry.1 += 1;
        }
    }

    fn buffered_bytes(&self) -> u64 {
        let node_bytes: u64 = self
            .node_chunks
            .iter()
            .map(|c| (c.2.len() as u64) * 16)
            .sum();
        node_bytes
            + (self.ways.len() as u64) * 32
            + (self.way_refs.len() as u64) * 8
            + (self.tags.len() as u64) * 8
            + (self.tagged_nodes.len() as u64) * 24
            + (self.relations.len() as u64) * 32
            + (self.rel_members.len() as u64) * 16
    }

    /// Account for newly buffered bytes and bail out with `BudgetExceeded` if
    /// in-memory staging exceeds the configured memory budget so the caller can
    /// fall back cleanly to the bounded-memory external pipeline.
    pub(super) fn check_budget(&mut self, budget: &MemoryBudget) -> Result<()> {
        let cur = self.buffered_bytes();
        let delta = cur.saturating_sub(self.accounted_bytes);
        self.accounted_bytes = cur;
        if budget.account(delta) {
            return Err(BudgetExceeded.into());
        }
        Ok(())
    }
}

/// Merged raw PBF data prior to reference resolution.
pub(super) struct RawStage {
    workers: Vec<WorkerStage>,
    strings: StringPool,
    freqs: Vec<(u64, u64)>,
    remaps: Vec<Vec<u32>>,
}

impl RawStage {
    pub(super) fn from_workers(mut workers: Vec<WorkerStage>) -> Self {
        if workers.len() == 1 {
            let mut w = workers.pop().unwrap();
            let strings = std::mem::replace(&mut w.strings, StringPool::new());
            let freqs = std::mem::take(&mut w.freqs);
            w.countable = Vec::new();
            return Self {
                workers: vec![w],
                strings,
                freqs,
                remaps: Vec::new(),
            };
        }
        let mut strings = StringPool::new();
        let mut freqs: Vec<(u64, u64)> = Vec::new();
        let mut remaps = Vec::with_capacity(workers.len());
        for w in &mut workers {
            let mut remap = Vec::with_capacity(w.strings.len());
            for local_id in 0..w.strings.len() {
                let s = w.strings.get(local_id as u32);
                let (gid, is_new) = strings.intern_ex(s);
                if is_new {
                    freqs.push((0, 0));
                }
                let f = w.freqs[local_id];
                let entry = &mut freqs[gid as usize];
                entry.0 += f.0;
                entry.1 += f.1;
                remap.push(gid);
            }
            w.strings = StringPool::new();
            w.freqs = Vec::new();
            w.countable = Vec::new();
            remaps.push(remap);
        }
        Self {
            workers,
            strings,
            freqs,
            remaps,
        }
    }

    pub(super) fn build_dictionary(&self, options: BuildOptions) -> Dictionary {
        Dictionary::build(&self.strings, &self.freqs, options)
    }

    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            workers: vec![WorkerStage::new()],
            strings: StringPool::new(),
            freqs: Vec::new(),
            remaps: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn add_node(&mut self, id: i64, lon: f64, lat: f64, tags: &Tags) -> Result<()> {
        let (x, y) = project(id, lon, lat)?;
        object_id(0, id)?;
        let (tag_start, tag_len) = self.push_test_tags(tags);
        let w = &mut self.workers[0];
        if w.node_chunks.is_empty() {
            w.node_chunks.push((0, true, Vec::new()));
        }
        let (_, sorted, nodes) = &mut w.node_chunks[0];
        if nodes.last().is_some_and(|last| id <= last.id) {
            *sorted = false;
        }
        nodes.push(RawNode { id, x, y });
        if tag_len > 0 {
            w.tagged_nodes.push(RawTaggedNode {
                id,
                tag_start,
                tag_len,
            });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn add_way(&mut self, id: i64, tags: &Tags, refs: Vec<i64>) -> Result<()> {
        object_id(1, id)?;
        for &n in &refs {
            object_id(0, n)?;
        }
        let (tag_start, tag_len) = self.push_test_tags(tags);
        let w = &mut self.workers[0];
        let ref_start = w.way_refs.len();
        let ref_len = refs.len() as u32;
        w.way_refs.extend(refs);
        w.ways.push(RawWay {
            id,
            tag_start,
            ref_start,
            tag_len,
            ref_len,
        });
        Ok(())
    }

    #[cfg(test)]
    fn push_test_tags(&mut self, tags: &Tags) -> (usize, u32) {
        let start = self.workers[0].tags.len();
        for (k, v) in tags.keys.iter().zip(&tags.values) {
            let kid = self.intern_and_count(k, true);
            let vid = self.intern_and_count(v, false);
            self.workers[0].tags.push((kid, vid));
        }
        (start, tags.keys.len() as u32)
    }

    #[cfg(test)]
    fn intern_and_count(&mut self, s: &str, is_key: bool) -> u32 {
        let (id, is_new) = self.strings.intern_ex(s);
        if is_new {
            self.freqs.push((0, 0));
        }
        if is_countable_word(s) {
            let entry = &mut self.freqs[id as usize];
            entry.0 += u64::from(is_key);
            entry.1 += 1;
        }
        id
    }
}

const MERC_BUCKETS: usize = 2048;
const MERC_MAX_LAT: f64 = 80.0;
const MERC_STEP: f64 = MERC_MAX_LAT / (MERC_BUCKETS as f64);
const MERC_INV_STEP: f64 = (MERC_BUCKETS as f64) / MERC_MAX_LAT;

pub(super) struct MercTable {
    // Each bucket covers [i * MERC_STEP, (i + 1) * MERC_STEP] centered at
    // (i + 0.5) * MERC_STEP; stores degree-4 Taylor coeffs in `lat - center`.
    coeffs: Box<[[f64; 5]; MERC_BUCKETS]>,
}

pub(super) fn merc_table() -> &'static MercTable {
    static TABLE: OnceLock<MercTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        use crate::coordinates::WORLD_WIDTH as WIDTH;
        let scale = WIDTH / std::f64::consts::TAU;
        let deg2rad = std::f64::consts::PI / 180.0;
        let mut coeffs = Box::new([[0.0f64; 5]; MERC_BUCKETS]);
        for (i, slot) in coeffs.iter_mut().enumerate() {
            let lat0 = (i as f64 + 0.5) * MERC_STEP;
            let phi = lat0 * deg2rad;
            let sec = 1.0 / phi.cos();
            let tan = phi.tan();
            let sec2 = sec * sec;
            let c0 = (((lat0 + 90.0) * std::f64::consts::PI / 360.0).tan().ln()) * scale;
            let d1 = scale * deg2rad;
            let c1 = sec * d1;
            let c2 = 0.5 * sec * tan * d1 * deg2rad;
            let c3 = (1.0 / 6.0) * sec * (2.0 * sec2 - 1.0) * d1 * deg2rad * deg2rad;
            let c4 =
                (1.0 / 24.0) * sec * tan * (6.0 * sec2 - 1.0) * d1 * deg2rad * deg2rad * deg2rad;
            *slot = [c0, c1, c2, c3, c4];
        }
        MercTable { coeffs }
    })
}

#[cold]
#[inline(never)]
fn project_y_exact(lat: f64) -> i32 {
    use crate::coordinates::WORLD_WIDTH as WIDTH;
    (((lat + 90.0) * std::f64::consts::PI / 360.0).tan().ln() * WIDTH / std::f64::consts::TAU)
        .round() as i32
}

/// Fast degree-4 Taylor Web Mercator projection for `|lat| < MERC_MAX_LAT`.
/// Max Taylor + f64 asymmetry error on (-80, 80) is < 1e-5 grid units; returns
/// `None` near a half-integer tie or outside `(-80, 80)` for exact fallback.
#[inline(always)]
fn project_y_table(lat: f64, table: &MercTable) -> Option<i32> {
    let alat = lat.abs();
    if alat < MERC_MAX_LAT {
        let idx = ((alat * MERC_INV_STEP) as usize).min(MERC_BUCKETS - 1);
        let c = &table.coeffs[idx];
        let d = alat - ((idx as f64) + 0.5) * MERC_STEP;
        let approx = (c[0] + d * (c[1] + d * (c[2] + d * (c[3] + d * c[4])))).copysign(lat);
        let rounded = approx.round();
        if (approx - rounded).abs() < 0.499 {
            return Some(rounded as i32);
        }
    }
    None
}

#[inline]
pub(super) fn project_with_table(
    id: i64,
    lon: f64,
    lat: f64,
    table: &MercTable,
) -> Result<(i32, i32)> {
    ensure!(
        (-180.0..=180.0).contains(&lon) && (-90.0..=90.0).contains(&lat),
        "invalid coordinates for node {id}"
    );
    // Keep the builder's persisted rounding and latitude cutoffs stable.
    use crate::coordinates::WORLD_WIDTH as WIDTH;
    let x = (lon * WIDTH / 360.0).round() as i32;
    let lat = lat.clamp(-85.05112878, 85.051128776);
    let y = project_y_table(lat, table).unwrap_or_else(|| project_y_exact(lat));
    Ok((x, y))
}

/// Fast bit-exact Web Mercator projection for standard PBF coordinates
/// (`granularity == 100 && lon_offset == 0 && lat_offset == 0`), avoiding
/// `OnceLock` loads, `checked_mul`, and floating-point divisions on 99.8% of nodes.
#[inline]
pub(super) fn project_std_raw(
    id: i64,
    lon_raw: i64,
    lat_raw: i64,
    table: &MercTable,
) -> Result<(i32, i32)> {
    ensure!(
        (-1_800_000_000..=1_800_000_000).contains(&lon_raw)
            && (-900_000_000..=900_000_000).contains(&lat_raw),
        "invalid coordinates for node {id}"
    );
    use crate::coordinates::WORLD_WIDTH as WIDTH;
    const LON_RAW_TO_X: f64 = WIDTH / 3_600_000_000.0;
    let approx_x = (lon_raw as f64) * LON_RAW_TO_X;
    let rounded_x = approx_x.round();
    let x = if (approx_x - rounded_x).abs() < 0.499 {
        rounded_x as i32
    } else {
        ((((lon_raw * 100) as f64) / 1e9) * WIDTH / 360.0).round() as i32
    };
    let lat = ((lat_raw as f64) * 1e-7).clamp(-85.05112878, 85.051128776);
    let y = project_y_table(lat, table).unwrap_or_else(|| {
        let exact_lat = (((lat_raw * 100) as f64) / 1e9).clamp(-85.05112878, 85.051128776);
        project_y_exact(exact_lat)
    });
    Ok((x, y))
}

#[inline]
#[cfg(test)]
pub(super) fn project(id: i64, lon: f64, lat: f64) -> Result<(i32, i32)> {
    project_with_table(id, lon, lat, merc_table())
}

#[derive(Clone, Copy)]
pub(super) struct FeatureRec {
    pub obj_id: i64,
    pub bounds: [i32; 4],
    pub tag_start: usize,
    pub tag_len: u32,
}

/// Complete resolved in-memory dataset shared read-only during directory build
/// and parallel tile encoding.
pub(super) struct BuiltDataset {
    pub strings: StringPool,
    pub str_meta: Vec<StrMeta>,
    pub name_str_id: Option<u32>,
    pub tags: Vec<(u32, u32)>,
    pub features: Vec<FeatureRec>,
    pub flags: Vec<u16>,
    /// Index of the first way in `features` (`0..way_base` are nodes).
    pub way_base: usize,
    /// Index of the first relation in `features` (`way_base..rel_base` are ways).
    pub rel_base: usize,
    /// Flat delta-encoded way coordinates + node IDs, indexed by `way_coord_spans`.
    pub way_coords: Vec<u8>,
    pub way_coord_spans: Vec<(u64, u32)>,
    /// Feature indices of way vertices that are also GOL node features.
    pub way_fnodes: Vec<u32>,
    pub way_fnode_offsets: Vec<u32>,
    /// Surviving relation members `(child_feat_idx, role_str_id)`.
    pub rel_members: Vec<(u32, u32)>,
    pub rel_member_offsets: Vec<usize>,
    /// Deduplicated sorted parent relation `feat_idx` for each feature.
    pub parent_links: Vec<u32>,
    pub parent_offsets: Vec<u32>,
}

impl BuiltDataset {
    #[inline]
    pub(super) fn feature(&self, fi: usize) -> FeatureRec {
        self.features[fi]
    }

    #[inline]
    pub(super) fn feature_tags(&self, f: &FeatureRec) -> &[(u32, u32)] {
        &self.tags[f.tag_start..f.tag_start + f.tag_len as usize]
    }

    #[inline]
    pub(super) fn append_way_coords(&self, fi: usize, dst: &mut Vec<u8>) {
        let wi = fi - self.way_base;
        let (start, len) = self.way_coord_spans[wi];
        let s = start as usize;
        dst.extend_from_slice(&self.way_coords[s..s + len as usize]);
    }

    #[inline]
    pub(super) fn way_fnodes(&self, fi: usize) -> &[u32] {
        let wi = fi - self.way_base;
        &self.way_fnodes
            [self.way_fnode_offsets[wi] as usize..self.way_fnode_offsets[wi + 1] as usize]
    }

    #[inline]
    pub(super) fn rel_members(&self, fi: usize) -> &[(u32, u32)] {
        let ri = fi - self.rel_base;
        &self.rel_members[self.rel_member_offsets[ri]..self.rel_member_offsets[ri + 1]]
    }

    #[inline]
    pub(super) fn parent_links(&self, fi: usize) -> &[u32] {
        &self.parent_links[self.parent_offsets[fi] as usize..self.parent_offsets[fi + 1] as usize]
    }

    #[inline]
    pub(super) fn body_weight_bytes(&self, fi: usize) -> u64 {
        if fi >= self.way_base && fi < self.rel_base {
            let wi = fi - self.way_base;
            let coords = u64::from(self.way_coord_spans[wi].1);
            let fnodes = (self.way_fnode_offsets[wi + 1] - self.way_fnode_offsets[wi]) as u64;
            coords + fnodes * 8
        } else {
            0
        }
    }
}

/// Fast bucketed lookup index over a sorted `RawNode` slice.
struct NodeIndex<'a> {
    nodes: &'a [RawNode],
    min_id: i64,
    max_id: i64,
    shift: u32,
    buckets: Vec<usize>,
}

impl<'a> NodeIndex<'a> {
    fn build(nodes: &'a [RawNode]) -> Self {
        if nodes.is_empty() {
            return Self {
                nodes,
                min_id: 0,
                max_id: -1,
                shift: 0,
                buckets: Vec::new(),
            };
        }
        let min_id = nodes[0].id;
        let max_id = nodes[nodes.len() - 1].id;
        let span = (max_id - min_id) as u64;
        let num_buckets = (nodes.len() / 8).next_power_of_two().clamp(1, 1 << 20);
        let mut shift = 0u32;
        while (span >> shift) >= num_buckets as u64 {
            shift += 1;
        }
        let mut buckets = vec![0usize; num_buckets + 1];
        let mut cur_bucket = 0usize;
        for (i, n) in nodes.iter().enumerate() {
            let b = ((n.id - min_id) as u64 >> shift) as usize;
            while cur_bucket < b {
                cur_bucket += 1;
                buckets[cur_bucket] = i;
            }
        }
        for slot in &mut buckets[cur_bucket + 1..] {
            *slot = nodes.len();
        }
        Self {
            nodes,
            min_id,
            max_id,
            shift,
            buckets,
        }
    }

    #[inline]
    fn find(&self, id: i64) -> Option<usize> {
        if id < self.min_id || id > self.max_id {
            return None;
        }
        let b = ((id - self.min_id) as u64 >> self.shift) as usize;
        let lo = self.buckets[b];
        let hi = self.buckets[b + 1];
        self.nodes[lo..hi]
            .binary_search_by_key(&id, |n| n.id)
            .ok()
            .map(|off| lo + off)
    }
}

fn mark_shared_xy(nodes: &[RawNode], node_flags: &[AtomicU8], workers: usize) {
    if nodes.len() < 2 {
        return;
    }
    let slots = (nodes.len().saturating_mul(4))
        .next_power_of_two()
        .clamp(1024, 1 << 29);
    let mask = slots - 1;
    // Pack 32 two-bit saturating counters per AtomicU64 (up to 128 MiB for 512M slots).
    let counts: Vec<AtomicU64> = (0..slots / 32).map(|_| AtomicU64::new(0)).collect();

    // Pass 1: 2-bit saturating counting filter (zero false negatives).
    let chunk_size = nodes.len().div_ceil(workers).max(4096);
    if workers <= 1 || nodes.len() <= chunk_size {
        for n in nodes {
            let s = (hash_xy(n.x, n.y) as usize) & mask;
            let word = &counts[s >> 5];
            let shift = (s & 31) * 2;
            let v = word.load(Ordering::Relaxed);
            let c = (v >> shift) & 3;
            if c < 2 {
                word.store(
                    (v & !(3u64 << shift)) | ((c + 1) << shift),
                    Ordering::Relaxed,
                );
            }
        }
    } else {
        std::thread::scope(|scope| {
            for chunk in nodes.chunks(chunk_size) {
                let counts = &counts;
                scope.spawn(move || {
                    for n in chunk {
                        let s = (hash_xy(n.x, n.y) as usize) & mask;
                        let word = &counts[s >> 5];
                        let shift = (s & 31) * 2;
                        if ((word.load(Ordering::Relaxed) >> shift) & 3) < 2 {
                            #[allow(deprecated)]
                            // Keep fetch_update for the minimum supported Rust version.
                            let _ = word.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                let c = (v >> shift) & 3;
                                (c < 2).then_some((v & !(3u64 << shift)) | ((c + 1) << shift))
                            });
                        }
                    }
                });
            }
        });
    }

    // Pass 2: collect candidates where counter >= 2 into 256 hash buckets.
    const BUCKETS: usize = 256;
    let per_worker_buckets: Vec<Vec<Vec<(i32, i32, u32)>>> =
        if workers <= 1 || nodes.len() <= chunk_size {
            let mut buckets = vec![Vec::new(); BUCKETS];
            for (idx, n) in nodes.iter().enumerate() {
                let h = hash_xy(n.x, n.y);
                let s = (h as usize) & mask;
                let shift = (s & 31) * 2;
                if ((counts[s >> 5].load(Ordering::Relaxed) >> shift) & 3) >= 2 {
                    buckets[(h >> 56) as usize].push((n.x, n.y, idx as u32));
                }
            }
            vec![buckets]
        } else {
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (ci, chunk) in nodes.chunks(chunk_size).enumerate() {
                    let base = ci * chunk_size;
                    let counts = &counts;
                    handles.push(scope.spawn(move || {
                        let mut buckets = vec![Vec::new(); BUCKETS];
                        for (off, n) in chunk.iter().enumerate() {
                            let h = hash_xy(n.x, n.y);
                            let s = (h as usize) & mask;
                            let shift = (s & 31) * 2;
                            if ((counts[s >> 5].load(Ordering::Relaxed) >> shift) & 3) >= 2 {
                                buckets[(h >> 56) as usize].push((n.x, n.y, (base + off) as u32));
                            }
                        }
                        buckets
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("shared_xy collector panicked"))
                    .collect()
            })
        };
    drop(counts);

    // Merge and sort each of the 256 buckets in parallel to identify exact duplicate (x, y).
    let mut merged: Vec<Vec<(i32, i32, u32)>> = (0..BUCKETS).map(|_| Vec::new()).collect();
    for worker_buckets in per_worker_buckets {
        for (b, mut vec) in worker_buckets.into_iter().enumerate() {
            if merged[b].is_empty() {
                merged[b] = vec;
            } else {
                merged[b].append(&mut vec);
            }
        }
    }

    let process_bucket = |bucket: &mut Vec<(i32, i32, u32)>| {
        if bucket.len() < 2 {
            return;
        }
        bucket.sort_unstable_by_key(|&(x, y, _)| (x, y));
        let mut i = 0;
        while i + 1 < bucket.len() {
            let (x, y, _) = bucket[i];
            let mut j = i + 1;
            while j < bucket.len() && bucket[j].0 == x && bucket[j].1 == y {
                j += 1;
            }
            if j - i > 1 {
                for &(_, _, idx) in &bucket[i..j] {
                    node_flags[idx as usize]
                        .fetch_or(NODE_SHARED_XY | NODE_IS_FEATURE, Ordering::Relaxed);
                }
            }
            i = j;
        }
    };

    if workers <= 1 {
        for bucket in &mut merged {
            process_bucket(bucket);
        }
    } else {
        let buckets_per_worker = BUCKETS.div_ceil(workers);
        std::thread::scope(|scope| {
            for slice in merged.chunks_mut(buckets_per_worker) {
                scope.spawn(move || {
                    for bucket in slice {
                        process_bucket(bucket);
                    }
                });
            }
        });
    }
}

/// In-place parallel sort for slices when input is not already sorted by key.
fn parallel_sort_by_key<T: Send + Copy, K: Ord + Send>(
    slice: &mut [T],
    key: fn(&T) -> K,
    workers: usize,
) {
    if workers <= 1 || slice.len() < 32_768 {
        slice.sort_unstable_by_key(key);
        return;
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        slice.par_sort_unstable_by_key(key);
    }
    #[cfg(not(feature = "parallel"))]
    {
        slice.sort_unstable_by_key(key);
    }
}

// Closed-way classification follows the CC0 osm-polygon-features tag list,
// using precomputed integer rules on `StrMeta` (zero string comparisons).
#[inline]
fn area_way(tags: &[(u32, u32)], meta: &[StrMeta]) -> bool {
    for &(k, v) in tags {
        if meta[k as usize].area_key_rule == AREA_KEY_AREA {
            let vf = meta[v as usize].area_val_flags;
            if (vf & AVAL_NO) != 0 {
                return false;
            }
            if (vf & AVAL_YES) != 0 {
                return true;
            }
            break;
        }
    }
    has_area_tag(tags, meta)
}

#[inline]
fn has_area_tag(tags: &[(u32, u32)], meta: &[StrMeta]) -> bool {
    tags.iter().any(|&(k, v)| {
        let rule = meta[k as usize].area_key_rule;
        if rule == AREA_KEY_NONE {
            return false;
        }
        let vm = meta[v as usize];
        let vf = vm.area_val_flags;
        if (vf & AVAL_NO) != 0 {
            return false;
        }
        if !matches_area_rule(rule, vf) {
            return false;
        }
        // Area rules operate on text values. A frequent decimal may be
        // dictionary text while the same spelling in a small file is numeric.
        vm.number_kind == 0 || vm.has_dict_code()
    })
}

#[inline]
fn relation_is_area(rtags: &[(u32, u32)], meta: &[StrMeta]) -> bool {
    for &(k, v) in rtags {
        if meta[k as usize].area_key_rule == AREA_KEY_TYPE {
            return (meta[v as usize].area_val_flags & AVAL_TYPE) != 0;
        }
    }
    has_area_tag(rtags, meta)
}

#[derive(Clone, Copy)]
struct ResolvedWay {
    id: i64,
    flags: u16,
    bounds: [i32; 4],
    tag_start: usize,
    tag_len: u32,
    task_idx: u32,
    coord_start: usize,
    coord_len: u32,
    fnode_start: usize,
    fnode_len: u32,
}

struct WayTaskOut {
    ways: Vec<ResolvedWay>,
    coords: Vec<u8>,
    fnodes: Vec<u32>,
    omitted: u64,
}

/// Resolve all OSM references, compute geometry & bounding boxes, classify areas,
/// synthesize GeoDesk annotations, and produce the compact `BuiltDataset`.
pub(super) fn resolve(
    mut raw: RawStage,
    dictionary: &Dictionary,
) -> Result<(BuiltDataset, BuildReport)> {
    let workers = worker_count().min(32);

    // Ensure synthetic annotation strings exist in the global string pool.
    let mut strings = raw.strings;
    let s_yes = strings.intern("yes");
    let s_outer = strings.intern("outer");
    let s_dup = strings.intern("geodesk:duplicate");
    let s_orphan = strings.intern("geodesk:orphan");
    let s_missing = strings.intern("geodesk:missing_members");
    let name_str_id = strings.find("name");
    let mut str_meta = dictionary.build_meta(&strings);

    // Remap per-worker string IDs into global string IDs and flatten tags in parallel.
    let mut tag_bases = Vec::with_capacity(raw.workers.len());
    let mut total_tags = 0usize;
    for w in &raw.workers {
        tag_bases.push(total_tags);
        total_tags += w.tags.len();
    }
    let has_remaps = !raw.remaps.is_empty();
    let mut tags = if raw.workers.len() == 1 {
        std::mem::take(&mut raw.workers[0].tags)
    } else {
        let mut tags = vec![(0u32, 0u32); total_tags];
        std::thread::scope(|scope| {
            let mut rest = tags.as_mut_slice();
            for ((w, remap), &tag_base) in raw
                .workers
                .iter_mut()
                .zip(raw.remaps.iter())
                .zip(&tag_bases)
            {
                let (dst, tail) = rest.split_at_mut(w.tags.len());
                rest = tail;
                scope.spawn(move || {
                    if has_remaps {
                        for (d, &(k, v)) in dst.iter_mut().zip(&w.tags) {
                            *d = (remap[k as usize], remap[v as usize]);
                        }
                        for m in &mut w.rel_members {
                            m.role = remap[m.role as usize];
                        }
                    } else {
                        dst.copy_from_slice(&w.tags);
                    }
                    w.tags = Vec::new();
                    if tag_base != 0 {
                        for n in &mut w.tagged_nodes {
                            n.tag_start += tag_base;
                        }
                        for way in &mut w.ways {
                            if way.tag_len > 0 {
                                way.tag_start += tag_base;
                            }
                        }
                        for rel in &mut w.relations {
                            if rel.tag_len > 0 {
                                rel.tag_start += tag_base;
                            }
                        }
                    }
                });
            }
        });
        tags
    };
    raw.remaps = Vec::new();

    // Append constant tag slices for synthetic node annotations.
    let orphan_tag_start = tags.len();
    tags.push((s_orphan, s_yes));
    let dup_tag_start = tags.len();
    tags.push((s_dup, s_yes));
    let both_tag_start = tags.len();
    tags.push((s_dup, s_yes));
    tags.push((s_orphan, s_yes));

    // Flatten raw nodes (fast-path when PBF node chunks are already strictly sorted).
    let mut node_chunks: Vec<(usize, bool, Vec<RawNode>)> = Vec::new();
    for w in &mut raw.workers {
        node_chunks.append(&mut w.node_chunks);
    }
    node_chunks.sort_unstable_by_key(|c| c.0);
    let mut total_nodes = 0usize;
    let mut globally_sorted = true;
    let mut prev_last = i64::MIN;
    let mut chunk_offsets = Vec::with_capacity(node_chunks.len());
    for (_, sorted, chunk) in &node_chunks {
        chunk_offsets.push(total_nodes);
        if !chunk.is_empty() {
            if !*sorted || chunk[0].id <= prev_last {
                globally_sorted = false;
            }
            prev_last = chunk[chunk.len() - 1].id;
            total_nodes += chunk.len();
        }
    }
    ensure!(
        total_nodes <= u32::MAX as usize,
        "extract exceeds 4 billion nodes"
    );

    let mut nodes = if node_chunks.len() == 1 {
        node_chunks.pop().unwrap().2
    } else {
        let mut nodes = vec![RawNode { id: 0, x: 0, y: 0 }; total_nodes];
        if workers <= 1 || total_nodes < 65_536 {
            for (offset, (_, _, chunk)) in chunk_offsets.iter().zip(node_chunks) {
                nodes[*offset..*offset + chunk.len()].copy_from_slice(&chunk);
            }
        } else {
            let chunks_per_worker = node_chunks.len().div_ceil(workers).max(1);
            std::thread::scope(|scope| {
                let mut rest = nodes.as_mut_slice();
                for group in node_chunks.chunks_mut(chunks_per_worker) {
                    let len: usize = group.iter().map(|c| c.2.len()).sum();
                    let (dst, tail) = rest.split_at_mut(len);
                    rest = tail;
                    scope.spawn(move || {
                        let mut pos = 0usize;
                        for (_, _, chunk) in group.iter_mut() {
                            dst[pos..pos + chunk.len()].copy_from_slice(chunk);
                            pos += chunk.len();
                            *chunk = Vec::new();
                        }
                    });
                }
            });
            drop(node_chunks);
        }
        nodes
    };

    if !globally_sorted {
        parallel_sort_by_key(&mut nodes, |n| n.id, workers);
        for pair in nodes.windows(2) {
            ensure!(
                pair[0].id != pair[1].id,
                "duplicate OSM node ID {}",
                pair[0].id
            );
        }
    }

    let node_index = NodeIndex::build(&nodes);
    let node_flags: Vec<AtomicU8> = (0..nodes.len()).map(|_| AtomicU8::new(0)).collect();

    // Mark tagged nodes and resolve their `node_idx`.
    let mut raw_tagged: Vec<RawTaggedNode> = Vec::new();
    for w in &mut raw.workers {
        raw_tagged.append(&mut w.tagged_nodes);
    }
    let mut tagged_by_idx: Vec<(u32, usize, u32)> = raw_tagged
        .into_iter()
        .filter_map(|t| {
            let idx = node_index.find(t.id)?;
            node_flags[idx].fetch_or(NODE_TAGGED | NODE_IS_FEATURE, Ordering::Relaxed);
            Some((idx as u32, t.tag_start, t.tag_len))
        })
        .collect();
    tagged_by_idx.sort_unstable_by_key(|&(idx, _, _)| idx);

    // Mark nodes sharing identical (x, y) coordinates.
    mark_shared_xy(&nodes, &node_flags, workers);

    // Flatten raw relations and mark relation-member nodes as features.
    let mut raw_rels: Vec<RawRelation> = Vec::new();
    let mut raw_members: Vec<RawMember> = Vec::new();
    for w in &mut raw.workers {
        let mem_base = raw_members.len();
        raw_members.append(&mut w.rel_members);
        for mut r in std::mem::take(&mut w.relations) {
            r.mem_start += mem_base;
            raw_rels.push(r);
        }
    }
    raw_rels.sort_unstable_by_key(|r| r.id);
    for pair in raw_rels.windows(2) {
        ensure!(
            pair[0].id != pair[1].id,
            "duplicate OSM relation ID {}",
            pair[0].id
        );
    }
    // Pre-resolve node member indices while `node_index` is alive.
    let mut rel_node_member_idx: Vec<u32> = vec![u32::MAX; raw_members.len()];
    for (mi, m) in raw_members.iter().enumerate() {
        if m.kind != 0 {
            continue;
        }
        if let Some(nidx) = node_index.find(m.child_id) {
            node_flags[nidx].fetch_or(NODE_REL_MEMBER | NODE_IS_FEATURE, Ordering::Relaxed);
            rel_node_member_idx[mi] = nidx as u32;
        }
    }

    // Parallel way resolution: validate vertices, classify areas, encode coordinates,
    // mark used nodes and feature-node links.
    const WAY_TASK_CHUNK: usize = 16_384;
    let mut way_tasks_input: Vec<(&[RawWay], &[i64])> = Vec::new();
    for w in &raw.workers {
        for chunk in w.ways.chunks(WAY_TASK_CHUNK) {
            way_tasks_input.push((chunk, &w.way_refs));
        }
    }

    let process_way_task = |task_idx: u32, ways_slice: &[RawWay], way_refs: &[i64]| -> WayTaskOut {
        let mut out = WayTaskOut {
            ways: Vec::with_capacity(ways_slice.len()),
            coords: Vec::with_capacity(ways_slice.len() * 24),
            fnodes: Vec::new(),
            omitted: 0,
        };
        let mut points: Vec<(i32, i32, u32, u8)> = Vec::new();
        for w in ways_slice {
            let mut refs = &way_refs[w.ref_start..w.ref_start + w.ref_len as usize];
            if refs.len() < 4 && refs.first() == refs.last() {
                out.omitted += 1;
                continue;
            }
            let mut flags = 8u16;
            let wtags = &tags[w.tag_start..w.tag_start + w.tag_len as usize];
            if refs.len() >= 4 && refs.first() == refs.last() && area_way(wtags, &str_meta) {
                flags |= 2;
                refs = &refs[..refs.len() - 1];
            }
            points.clear();
            let (mut x1, mut y1, mut x2, mut y2) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
            let mut complete = true;
            for &nid in refs {
                let Some(nidx) = node_index.find(nid) else {
                    complete = false;
                    break;
                };
                let node = nodes[nidx];
                x1 = x1.min(node.x);
                y1 = y1.min(node.y);
                x2 = x2.max(node.x);
                y2 = y2.max(node.y);
                let nf = node_flags[nidx].load(Ordering::Relaxed);
                points.push((node.x, node.y, nidx as u32, nf));
            }
            if !complete || points.len() < 2 {
                out.omitted += 1;
                continue;
            }
            let fnode_start = out.fnodes.len();
            for &(_, _, nidx, nf) in &points {
                if (nf & NODE_IS_FEATURE) != 0 {
                    out.fnodes.push(nidx);
                }
            }
            let fnode_len = (out.fnodes.len() - fnode_start) as u32;
            if fnode_len > 0 {
                flags |= 32;
                for &(_, _, nidx, nf) in &points {
                    if (nf & NODE_IS_FEATURE) != 0 && (nf & NODE_WAY_LINK) == 0 {
                        node_flags[nidx as usize].fetch_or(NODE_WAY_LINK, Ordering::Relaxed);
                    }
                }
            }
            let coord_start = out.coords.len();
            out.coords.reserve(points.len() * 10);
            varint(&mut out.coords, points.len() as u64);
            let (mut px, mut py) = (x1, y1);
            for &(x, y, nidx, nf) in &points {
                if (nf & NODE_USED_BY_WAY) == 0 {
                    node_flags[nidx as usize].fetch_or(NODE_USED_BY_WAY, Ordering::Relaxed);
                }
                signed(&mut out.coords, i64::from(x) - i64::from(px));
                signed(&mut out.coords, i64::from(y) - i64::from(py));
                (px, py) = (x, y);
            }
            let mut prev = 0i64;
            for &nid in refs {
                signed(&mut out.coords, nid - prev);
                prev = nid;
            }
            let coord_len = (out.coords.len() - coord_start) as u32;
            out.ways.push(ResolvedWay {
                id: w.id,
                flags,
                bounds: [x1, y1, x2, y2],
                tag_start: w.tag_start,
                tag_len: w.tag_len,
                task_idx,
                coord_start,
                coord_len,
                fnode_start,
                fnode_len,
            });
        }
        out
    };

    let way_task_outs: Vec<WayTaskOut> = if workers <= 1 || way_tasks_input.len() <= 1 {
        way_tasks_input
            .iter()
            .enumerate()
            .map(|(ti, &(ws, wr))| process_way_task(ti as u32, ws, wr))
            .collect()
    } else {
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let mut results: Vec<Option<WayTaskOut>> =
            (0..way_tasks_input.len()).map(|_| None).collect();
        let results_mutex = std::sync::Mutex::new(&mut results);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(way_tasks_input.len()) {
                let next_task = &next_task;
                let way_tasks_input = &way_tasks_input;
                let results_mutex = &results_mutex;
                scope.spawn(move || {
                    loop {
                        let ti = next_task.fetch_add(1, Ordering::Relaxed);
                        if ti >= way_tasks_input.len() {
                            break;
                        }
                        let (ws, wr) = way_tasks_input[ti];
                        let out = process_way_task(ti as u32, ws, wr);
                        results_mutex.lock().unwrap()[ti] = Some(out);
                    }
                });
            }
        });
        results.into_iter().map(|o| o.unwrap()).collect()
    };

    // Free raw way inputs immediately.
    for w in &mut raw.workers {
        w.ways = Vec::new();
        w.way_refs = Vec::new();
    }
    drop(node_index);

    // Build compact BitRank (1.5 bits/node, 21x smaller than Vec<u32>) and emit node features.
    let node_rank = BitRank::from_node_flags(&node_flags, NODE_IS_FEATURE, NODE_USED_BY_WAY)?;
    let num_node_features = node_rank.total_features();
    let node_chunk_size = nodes.len().div_ceil(workers).max(16_384);
    let mut node_chunk_counts = Vec::new();
    let mut running_nfeat = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < nodes.len() {
        let chunk_end = (chunk_start + node_chunk_size).min(nodes.len());
        let end_feat = node_rank.rank(chunk_end);
        node_chunk_counts.push(end_feat - running_nfeat);
        running_nfeat = end_feat;
        chunk_start = chunk_end;
    }

    let mut features = vec![
        FeatureRec {
            obj_id: 0,
            bounds: [0; 4],
            tag_start: 0,
            tag_len: 0,
        };
        num_node_features
    ];
    let mut flags = vec![0u16; num_node_features];

    let emit_node_chunk = |base_nidx: usize,
                           nodes_slice: &[RawNode],
                           nflags_slice: &[AtomicU8],
                           feat_out: &mut [FeatureRec],
                           flag_out: &mut [u16]| {
        let mut tcursor = tagged_by_idx.partition_point(|&(idx, _, _)| (idx as usize) < base_nidx);
        let mut out_pos = 0usize;
        for (off, (n, nf)) in nodes_slice.iter().zip(nflags_slice).enumerate() {
            let v = nf.load(Ordering::Relaxed);
            let is_feature = (v & NODE_IS_FEATURE) != 0;
            let used_by_way = (v & NODE_USED_BY_WAY) != 0;
            if !is_feature && used_by_way {
                continue;
            }
            let nidx = (base_nidx + off) as u32;
            let (tag_start, tag_len) = if (v & NODE_TAGGED) != 0 {
                while tcursor < tagged_by_idx.len() && tagged_by_idx[tcursor].0 < nidx {
                    tcursor += 1;
                }
                let (_, ts, tl) = tagged_by_idx[tcursor];
                tcursor += 1;
                (ts, tl)
            } else if (v & NODE_SHARED_XY) != 0 {
                if (v & NODE_WAY_LINK) == 0 && (v & NODE_REL_MEMBER) == 0 {
                    (both_tag_start, 2)
                } else {
                    (dup_tag_start, 1)
                }
            } else if (v & NODE_REL_MEMBER) != 0 {
                (0, 0)
            } else {
                (orphan_tag_start, 1)
            };
            let mut f = 0u16;
            if (v & NODE_SHARED_XY) != 0 {
                f |= 256;
            }
            if (v & NODE_WAY_LINK) != 0 {
                f |= 32;
            }
            feat_out[out_pos] = FeatureRec {
                obj_id: n.id * 4,
                bounds: [n.x, n.y, n.x, n.y],
                tag_start,
                tag_len,
            };
            flag_out[out_pos] = f;
            out_pos += 1;
        }
    };

    if workers <= 1 || nodes.len() <= node_chunk_size {
        emit_node_chunk(0, &nodes, &node_flags, &mut features, &mut flags);
    } else {
        std::thread::scope(|scope| {
            let mut feat_rest = features.as_mut_slice();
            let mut flag_rest = flags.as_mut_slice();
            for (ci, ((ns, nfs), &cnt)) in nodes
                .chunks(node_chunk_size)
                .zip(node_flags.chunks(node_chunk_size))
                .zip(&node_chunk_counts)
                .enumerate()
            {
                let (fo, ft) = feat_rest.split_at_mut(cnt);
                feat_rest = ft;
                let (flo, flt) = flag_rest.split_at_mut(cnt);
                flag_rest = flt;
                let base_nidx = ci * node_chunk_size;
                let emit = &emit_node_chunk;
                scope.spawn(move || emit(base_nidx, ns, nfs, fo, flo));
            }
        });
    }

    // Free raw nodes & flags immediately!
    drop(nodes);
    drop(node_flags);
    drop(tagged_by_idx);

    // Remap relation node members from `node_idx` to `feat_idx` via BitRank.
    for slot in &mut rel_node_member_idx {
        if *slot != u32::MAX {
            *slot = node_rank.get(u64::from(*slot));
        }
    }

    // Collect resolved ways, check/sort by ID, flatten coords & remap fnodes.
    let mut omitted_ways = 0u64;
    let mut total_ways = 0usize;
    for task in &way_task_outs {
        omitted_ways += task.omitted;
        total_ways += task.ways.len();
    }
    let mut resolved_ways = Vec::with_capacity(total_ways);
    let mut ways_sorted = true;
    let mut prev_wid = i64::MIN;
    for task in &way_task_outs {
        for &w in &task.ways {
            if w.id <= prev_wid {
                ways_sorted = false;
            }
            prev_wid = w.id;
            resolved_ways.push(w);
        }
    }
    if !ways_sorted {
        parallel_sort_by_key(&mut resolved_ways, |w| w.id, workers);
        for pair in resolved_ways.windows(2) {
            ensure!(
                pair[0].id != pair[1].id,
                "duplicate OSM way ID {}",
                pair[0].id
            );
        }
    }

    let way_base = features.len();
    let mut way_coord_spans = Vec::with_capacity(resolved_ways.len());
    let mut way_fnode_offsets: Vec<u32> = Vec::with_capacity(resolved_ways.len() + 1);
    let mut total_coords = 0usize;
    let mut total_fnodes = 0usize;
    way_fnode_offsets.push(0);
    for w in &resolved_ways {
        way_coord_spans.push((total_coords as u64, w.coord_len));
        total_coords += w.coord_len as usize;
        total_fnodes += w.fnode_len as usize;
        way_fnode_offsets
            .push(u32::try_from(total_fnodes).map_err(|_| {
                anyhow::anyhow!("way feature-node table exceeds 4 billion entries")
            })?);
    }

    features.resize(
        way_base + resolved_ways.len(),
        FeatureRec {
            obj_id: 0,
            bounds: [0; 4],
            tag_start: 0,
            tag_len: 0,
        },
    );
    flags.resize(way_base + resolved_ways.len(), 0);
    let mut way_coords = vec![0u8; total_coords];
    let mut way_fnodes = vec![0u32; total_fnodes];

    let way_chunk_size = resolved_ways.len().div_ceil(workers).max(16_384);
    if workers <= 1 || resolved_ways.len() <= way_chunk_size {
        for (i, w) in resolved_ways.iter().enumerate() {
            features[way_base + i] = FeatureRec {
                obj_id: w.id * 4 + 1,
                bounds: w.bounds,
                tag_start: w.tag_start,
                tag_len: w.tag_len,
            };
            flags[way_base + i] = w.flags;
            let src_task = &way_task_outs[w.task_idx as usize];
            let (cs, clen) = way_coord_spans[i];
            let cs = cs as usize;
            way_coords[cs..cs + clen as usize].copy_from_slice(
                &src_task.coords[w.coord_start..w.coord_start + w.coord_len as usize],
            );
            let fs = way_fnode_offsets[i] as usize;
            for (dst, &nidx) in way_fnodes[fs..way_fnode_offsets[i + 1] as usize]
                .iter_mut()
                .zip(&src_task.fnodes[w.fnode_start..w.fnode_start + w.fnode_len as usize])
            {
                *dst = node_rank.get(u64::from(nidx));
            }
        }
    } else {
        std::thread::scope(|scope| {
            let mut feat_rest = &mut features[way_base..];
            let mut flag_rest = &mut flags[way_base..];
            let mut coord_rest = way_coords.as_mut_slice();
            let mut fnode_rest = way_fnodes.as_mut_slice();
            for (ci, wslice) in resolved_ways.chunks(way_chunk_size).enumerate() {
                let start_i = ci * way_chunk_size;
                let end_i = start_i + wslice.len();
                let c_base = way_coord_spans[start_i].0 as usize;
                let c_end = if end_i == resolved_ways.len() {
                    total_coords
                } else {
                    way_coord_spans[end_i].0 as usize
                };
                let c_len = c_end - c_base;
                let f_len = (way_fnode_offsets[end_i] - way_fnode_offsets[start_i]) as usize;
                let f_base = way_fnode_offsets[start_i] as usize;
                let (fo, ft) = feat_rest.split_at_mut(wslice.len());
                feat_rest = ft;
                let (flo, flt) = flag_rest.split_at_mut(wslice.len());
                flag_rest = flt;
                let (co, ct) = coord_rest.split_at_mut(c_len);
                coord_rest = ct;
                let (fno, fnt) = fnode_rest.split_at_mut(f_len);
                fnode_rest = fnt;
                let way_task_outs = &way_task_outs;
                let node_rank = &node_rank;
                let way_coord_spans = &way_coord_spans;
                let way_fnode_offsets = &way_fnode_offsets;
                scope.spawn(move || {
                    for (off, w) in wslice.iter().enumerate() {
                        let gi = start_i + off;
                        fo[off] = FeatureRec {
                            obj_id: w.id * 4 + 1,
                            bounds: w.bounds,
                            tag_start: w.tag_start,
                            tag_len: w.tag_len,
                        };
                        flo[off] = w.flags;
                        let src_task = &way_task_outs[w.task_idx as usize];
                        let cs = way_coord_spans[gi].0 as usize - c_base;
                        let ce = cs + way_coord_spans[gi].1 as usize;
                        co[cs..ce].copy_from_slice(
                            &src_task.coords[w.coord_start..w.coord_start + w.coord_len as usize],
                        );
                        let fs = way_fnode_offsets[gi] as usize - f_base;
                        let fe = way_fnode_offsets[gi + 1] as usize - f_base;
                        for (dst, &nidx) in fno[fs..fe].iter_mut().zip(
                            &src_task.fnodes[w.fnode_start..w.fnode_start + w.fnode_len as usize],
                        ) {
                            *dst = node_rank.get(u64::from(nidx));
                        }
                    }
                });
            }
        });
    }
    drop(way_task_outs);
    drop(resolved_ways);
    drop(node_rank);

    // Resolve relations, transitive bounds, omissions, missing_members, areas, and parent links.
    let rel_base = features.len();
    let way_features = &features[way_base..rel_base];
    let mut rel_bounds: Vec<Option<[i32; 4]>> = vec![None; raw_rels.len()];
    let mut nested_edges: Vec<(usize, usize)> = Vec::new();
    // Pre-resolved member target: for kind 0 -> node feat_idx, kind 1 -> way feat_idx,
    // kind 2 -> raw_rel index (converted to feat_idx after omission).
    let mut member_target: Vec<u32> = vec![u32::MAX; raw_members.len()];

    let merge_bounds = |dst: &mut Option<[i32; 4]>, b: [i32; 4]| -> bool {
        match dst {
            None => {
                *dst = Some(b);
                true
            }
            Some(cur) => {
                let changed = b[0] < cur[0] || b[1] < cur[1] || b[2] > cur[2] || b[3] > cur[3];
                if changed {
                    cur[0] = cur[0].min(b[0]);
                    cur[1] = cur[1].min(b[1]);
                    cur[2] = cur[2].max(b[2]);
                    cur[3] = cur[3].max(b[3]);
                }
                changed
            }
        }
    };

    for (ri, r) in raw_rels.iter().enumerate() {
        let end = r.mem_start + r.mem_len as usize;
        for mi in r.mem_start..end {
            let m = raw_members[mi];
            match m.kind {
                0 => {
                    let fidx = rel_node_member_idx[mi];
                    if fidx != u32::MAX {
                        member_target[mi] = fidx;
                        merge_bounds(&mut rel_bounds[ri], features[fidx as usize].bounds);
                    }
                }
                1 => {
                    let target_obj_id = m.child_id * 4 + 1;
                    if let Ok(off) = way_features.binary_search_by_key(&target_obj_id, |f| f.obj_id)
                    {
                        let fidx = (way_base + off) as u32;
                        member_target[mi] = fidx;
                        merge_bounds(&mut rel_bounds[ri], way_features[off].bounds);
                    }
                }
                _ => {
                    if let Ok(child_ri) = raw_rels.binary_search_by_key(&m.child_id, |rr| rr.id) {
                        member_target[mi] = child_ri as u32;
                        nested_edges.push((ri, child_ri));
                    }
                }
            }
        }
    }
    nested_edges.sort_unstable();
    nested_edges.dedup();

    // Fixed-point propagation of transitive relation bounds (cycles converge).
    loop {
        let mut changed = false;
        for &(parent_ri, child_ri) in &nested_edges {
            if let Some(cb) = rel_bounds[child_ri] {
                changed |= merge_bounds(&mut rel_bounds[parent_ri], cb);
            }
        }
        if !changed {
            break;
        }
    }

    // Map surviving raw relations to final feature indices.
    let mut raw_rel_to_feat: Vec<u32> = vec![u32::MAX; raw_rels.len()];
    let mut omitted_relations = 0u64;
    let mut surviving_rels: Vec<usize> = Vec::with_capacity(raw_rels.len());
    for (ri, bounds) in rel_bounds.iter().enumerate() {
        if bounds.is_some() {
            raw_rel_to_feat[ri] = (rel_base + surviving_rels.len()) as u32;
            surviving_rels.push(ri);
        } else {
            omitted_relations += 1;
        }
    }

    // Count omitted members across ALL raw relations
    // and assemble surviving relations' members, missing_members tags, area flag, and parent links.
    let mut omitted_members = 0u64;
    for (ri, r) in raw_rels.iter().enumerate() {
        if rel_bounds[ri].is_none() {
            let end = r.mem_start + r.mem_len as usize;
            for mi in r.mem_start..end {
                let m = raw_members[mi];
                let alive = match m.kind {
                    0 | 1 => member_target[mi] != u32::MAX,
                    _ => {
                        let t = member_target[mi];
                        t != u32::MAX && raw_rel_to_feat[t as usize] != u32::MAX
                    }
                };
                if !alive {
                    omitted_members += 1;
                }
            }
        }
    }

    ensure!(
        rel_base + surviving_rels.len() < u32::MAX as usize,
        "dataset exceeds 4 billion features"
    );

    let mut rel_members: Vec<(u32, u32)> = Vec::new();
    let mut rel_member_offsets: Vec<usize> = Vec::with_capacity(surviving_rels.len() + 1);
    rel_member_offsets.push(0);
    let mut parent_pairs: Vec<(u32, u32)> = Vec::new();

    for &ri in &surviving_rels {
        let r = raw_rels[ri];
        let parent_fidx = raw_rel_to_feat[ri];
        let end = r.mem_start + r.mem_len as usize;
        let mut missing = 0u64;
        let mut has_outer = false;
        for mi in r.mem_start..end {
            let m = raw_members[mi];
            let child_fidx = match m.kind {
                0 | 1 => member_target[mi],
                _ => {
                    let t = member_target[mi];
                    if t == u32::MAX {
                        u32::MAX
                    } else {
                        raw_rel_to_feat[t as usize]
                    }
                }
            };
            if child_fidx == u32::MAX {
                omitted_members += 1;
                missing += 1;
            } else {
                if m.role == s_outer {
                    has_outer = true;
                }
                rel_members.push((child_fidx, m.role));
                parent_pairs.push((child_fidx, parent_fidx));
            }
        }
        rel_member_offsets.push(rel_members.len());

        let mut tag_start = r.tag_start;
        let mut tag_len = r.tag_len;
        if missing > 0 {
            let val_str = missing.to_string();
            let (val_id, is_new) = strings.intern_ex(&val_str);
            if is_new {
                str_meta.push(dictionary.str_meta(&val_str));
            }
            let slice = &mut tags[tag_start..tag_start + tag_len as usize];
            if let Some(slot) = slice.iter_mut().find(|(k, _)| *k == s_missing) {
                slot.1 = val_id;
            } else {
                let new_start = tags.len();
                tags.reserve(tag_len as usize + 1);
                for i in 0..tag_len as usize {
                    let pair = tags[tag_start + i];
                    tags.push(pair);
                }
                tags.push((s_missing, val_id));
                tag_start = new_start;
                tag_len += 1;
            }
        }

        let mut rflags = 16u16;
        if has_outer {
            let rtags = &tags[tag_start..tag_start + tag_len as usize];
            if relation_is_area(rtags, &str_meta) {
                rflags |= 2;
            }
        }

        features.push(FeatureRec {
            obj_id: r.id * 4 + 2,
            bounds: rel_bounds[ri].unwrap(),
            tag_start,
            tag_len,
        });
        flags.push(rflags);
    }

    // Build deduplicated parent relation backlinks CSR and set flag bit 4.
    parent_pairs.sort_unstable();
    parent_pairs.dedup();
    ensure!(
        parent_pairs.len() <= u32::MAX as usize,
        "parent relation table exceeds 4 billion entries"
    );
    let mut parent_offsets = vec![0u32; features.len() + 1];
    for &(child_fidx, _) in &parent_pairs {
        flags[child_fidx as usize] |= 4;
        parent_offsets[child_fidx as usize + 1] += 1;
    }
    for i in 1..parent_offsets.len() {
        parent_offsets[i] += parent_offsets[i - 1];
    }
    let parent_links: Vec<u32> = parent_pairs.into_iter().map(|(_, p)| p).collect();

    strings.shrink_lookup();

    let report = BuildReport {
        features: features.len() as u64,
        omitted_ways,
        omitted_relations,
        omitted_members,
        tiles: 0,
    };
    let dataset = BuiltDataset {
        strings,
        str_meta,
        name_str_id,
        tags,
        features,
        flags,
        way_base,
        rel_base,
        way_coords,
        way_coord_spans,
        way_fnodes,
        way_fnode_offsets,
        rel_members,
        rel_member_offsets,
        parent_links,
        parent_offsets,
    };
    Ok((dataset, report))
}
