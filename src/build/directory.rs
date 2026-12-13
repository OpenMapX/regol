//! Quadtree tile directory construction, feature placement, border duplication,
//! and cross-tile export indexing.
use super::{
    TileZooms,
    spill::{BitRank, MemoryBudget},
    stage::BuiltDataset,
    strings::{FxHashMap, FxHashSet},
    worker_count,
};
use anyhow::{Result, ensure};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

const MAX_ZOOM: u32 = 12;
pub(super) const TARGET_TILE_BYTES: u64 = 16 * 1024 * 1024;
const LUT_KEYS: usize = 1 << 15; // zooms 0..=7 (keys 1..32768 -> 128 KiB flat LUT)

#[inline]
fn tile_bounds(key: u32) -> [i32; 4] {
    let zoom = key.ilog2() / 2;
    let mut col = 0u32;
    let mut row = 0u32;
    for level in 0..zoom {
        let shift = (zoom - 1 - level) * 2;
        let quad = (key >> shift) & 3;
        col = (col << 1) | (quad & 1);
        row = (row << 1) | ((quad >> 1) & 1);
    }
    let size = 1i64 << (32 - zoom);
    let left = i64::from(i32::MIN) + i64::from(col) * size;
    let top = i64::from(i32::MAX) - i64::from(row) * size;
    [
        left as i32,
        (top - size + 1) as i32,
        (left + size - 1) as i32,
        top as i32,
    ]
}

#[inline]
fn intersects(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

#[allow(clippy::too_many_arguments)]
fn collect_covering_leaves(
    key: u32,
    bbox: [i32; 4],
    zooms: TileZooms,
    key_to_tile: &FxHashMap<u32, u32>,
    bounds_map: &FxHashMap<u32, [i32; 4]>,
    has_children: &FxHashSet<u32>,
    limit: usize,
    out: &mut Vec<(u32, [i32; 4])>,
) -> bool {
    if !has_children.contains(&key) {
        if out.len() >= limit {
            return false;
        }
        out.push((key_to_tile[&key], bounds_map[&key]));
        return true;
    }
    for child_key in zooms.children(key) {
        let Some(&child_bounds) = bounds_map.get(&child_key) else {
            // An uncovered child quadrant exists; check if bbox actually touches it.
            if intersects(bbox, tile_bounds(child_key)) {
                return false;
            }
            continue;
        };
        if !intersects(bbox, child_bounds) {
            continue;
        }
        if !collect_covering_leaves(
            child_key,
            bbox,
            zooms,
            key_to_tile,
            bounds_map,
            has_children,
            limit,
            out,
        ) {
            return false;
        }
    }
    true
}

#[inline]
fn spread12(mut v: u32) -> u32 {
    v = (v | (v << 8)) & 0x00ff_00ff;
    v = (v | (v << 4)) & 0x0f0f_0f0f;
    v = (v | (v << 2)) & 0x3333_3333;
    v = (v | (v << 1)) & 0x5555_5555;
    v
}

// A leading 1 followed by the quadrant at each zoom. A feature is stored
// once in a tile enclosing its entire bounding box unless border-duplicated.
#[inline]
pub(super) fn cell(bbox: [i32; 4]) -> u32 {
    let col = |x: i32| x as u32 ^ (1 << 31);
    let row = |y: i32| !col(y);
    let (west, south, east, north) = (col(bbox[0]), row(bbox[1]), col(bbox[2]), row(bbox[3]));
    let depth = ((west ^ east) | (north ^ south))
        .leading_zeros()
        .min(MAX_ZOOM);
    let morton24 = spread12(west >> 20) | (spread12(north >> 20) << 1);
    (1u32 << (depth * 2)) | (morton24 >> ((MAX_ZOOM - depth) * 2))
}

struct TipLookup {
    lut: Vec<u32>,
    deep: FxHashMap<u32, u32>,
}

impl TipLookup {
    fn new(key_to_tile: &FxHashMap<u32, u32>) -> Self {
        let mut lut = vec![u32::MAX; LUT_KEYS];
        let mut deep = FxHashMap::default();
        for (&key, &tile_idx) in key_to_tile {
            if (key as usize) < LUT_KEYS {
                lut[key as usize] = tile_idx;
            } else {
                deep.insert(key, tile_idx);
            }
        }
        Self { lut, deep }
    }

    #[inline]
    fn find_tile_and_key(&self, mut key: u32) -> (u32, u32) {
        loop {
            if (key as usize) < LUT_KEYS {
                let t = self.lut[key as usize];
                if t != u32::MAX {
                    return (t, key);
                }
            } else if let Some(&t) = self.deep.get(&key) {
                return (t, key);
            }
            key >>= 2;
        }
    }

    #[inline]
    fn find_tile(&self, key: u32) -> u32 {
        self.find_tile_and_key(key).0
    }
}

pub(super) struct TileMapper {
    lookup: TipLookup,
    key_to_tile: FxHashMap<u32, u32>,
    pub tile_keys: Vec<u32>,
    bounds_map: FxHashMap<u32, [i32; 4]>,
    has_children: FxHashSet<u32>,
    zooms: TileZooms,
    max_duplicate_tiles: usize,
}

impl TileMapper {
    /// Build a `Directory` and a `TileMapper` directly from pre-accumulated
    /// per-cell leaf weights (eliminating an extra scan over all features).
    pub(super) fn build_directory(
        leaf_weights: FxHashMap<u32, u64>,
        target: u64,
        max_duplicate_tiles: usize,
        zooms: TileZooms,
    ) -> Result<(Directory, Self)> {
        let mut weights = FxHashMap::<u32, u64>::default();
        for (mut key, bytes) in leaf_weights {
            while key != 0 {
                *weights.entry(key).or_insert(0) += bytes;
                key >>= 2;
            }
        }
        let mut dir = Directory {
            words: vec![0, 0, 0],
            tips: Vec::new(),
            zooms: match zooms {
                TileZooms::Consecutive => 0b11,
                TileZooms::Even => 0b101,
            },
        };
        let mut key_to_tile = FxHashMap::default();
        let mut has_children = FxHashSet::default();
        dir.branch(
            1,
            1,
            &weights,
            target,
            &mut key_to_tile,
            &mut has_children,
            zooms,
        );
        dir.words[0] = u32::try_from((dir.words.len() - 1) * 4)?;
        ensure!(
            dir.words[0] < 1 << 30,
            "tile index exceeds GOL segment limit"
        );
        let lookup = TipLookup::new(&key_to_tile);
        let bounds_map: FxHashMap<u32, [i32; 4]> = if max_duplicate_tiles > 1 {
            key_to_tile.keys().map(|&k| (k, tile_bounds(k))).collect()
        } else {
            FxHashMap::default()
        };
        let mut tile_keys = vec![0u32; dir.tips.len()];
        for (&k, &t) in &key_to_tile {
            tile_keys[t as usize] = k;
        }
        Ok((
            dir,
            Self {
                lookup,
                key_to_tile,
                tile_keys,
                bounds_map,
                has_children,
                zooms,
                max_duplicate_tiles,
            },
        ))
    }

    #[inline]
    pub(super) fn tile_has_children(&self, tile_idx: usize) -> bool {
        self.has_children.contains(&self.tile_keys[tile_idx])
    }

    #[inline]
    fn find_tile(&self, key: u32) -> u32 {
        self.lookup.find_tile(key)
    }

    /// Resolve a feature's canonical home `tile_idx` and all `(tile_idx, dup_flags)`
    /// placements into `out` (reusing `leaves` scratch).
    #[inline]
    pub(super) fn place(
        &self,
        bbox: [i32; 4],
        leaves: &mut Vec<(u32, [i32; 4])>,
        out: &mut Vec<(u32, u16)>,
    ) -> u32 {
        out.clear();
        let (home_t, key) = self.lookup.find_tile_and_key(cell(bbox));
        if self.max_duplicate_tiles <= 1 || !self.has_children.contains(&key) {
            out.push((home_t, 0));
            return home_t;
        }
        leaves.clear();
        let duplicated = collect_covering_leaves(
            key,
            bbox,
            self.zooms,
            &self.key_to_tile,
            &self.bounds_map,
            &self.has_children,
            self.max_duplicate_tiles,
            leaves,
        ) && leaves.len() > 1;
        if duplicated {
            let mut canonical = None;
            for &(leaf_t, tb) in leaves.iter() {
                let dup = (if bbox[0] < tb[0] { 64u16 } else { 0 })
                    | (if bbox[3] > tb[3] { 128u16 } else { 0 });
                out.push((leaf_t, dup));
                if dup == 0 {
                    canonical = Some(leaf_t);
                }
            }
            canonical.unwrap_or(leaves[0].0)
        } else {
            out.push((home_t, 0));
            home_t
        }
    }
}

pub(super) struct Directory {
    pub words: Vec<u32>,
    pub tips: Vec<u32>,
    pub zooms: u32,
}

enum HomeTile {
    U16 { tile_idx: Vec<u16>, tips: Vec<u32> },
    U32 { tile_idx: Vec<u32>, tips: Vec<u32> },
}

impl HomeTile {
    #[inline]
    fn tile_idx(&self, fi: usize) -> usize {
        match self {
            Self::U16 { tile_idx, .. } => tile_idx[fi] as usize,
            Self::U32 { tile_idx, .. } => tile_idx[fi] as usize,
        }
    }

    #[inline]
    fn tip(&self, fi: usize) -> u32 {
        match self {
            Self::U16 { tile_idx, tips } => tips[tile_idx[fi] as usize],
            Self::U32 { tile_idx, tips } => tips[tile_idx[fi] as usize],
        }
    }
}

pub(super) struct Placement {
    /// Canonical home tile index for each feature (`0..num_features`).
    home_tile: HomeTile,
    /// Compact O(1) rank over exported features (1.5 bits/feature) + dense export indices.
    export_rank: BitRank,
    tex_values: Vec<u32>,
    /// Flat per-tile placements `(feat_idx, dup_flags)`, in ascending `feat_idx` order.
    tile_placements: Vec<(u32, u16)>,
    tile_offsets: Vec<usize>,
}

impl Placement {
    #[inline]
    pub(super) fn tile_slice(&self, tile_idx: usize) -> &[(u32, u16)] {
        &self.tile_placements[self.tile_offsets[tile_idx]..self.tile_offsets[tile_idx + 1]]
    }

    #[inline]
    pub(super) fn home_tip(&self, fi: usize) -> u32 {
        self.home_tile.tip(fi)
    }

    #[inline]
    pub(super) fn tex(&self, fi: usize) -> u32 {
        let slot = self.export_rank.get(fi as u64);
        if slot == u32::MAX {
            u32::MAX
        } else {
            self.tex_values[slot as usize]
        }
    }
}

impl TileZooms {
    // Directory slots go left to right in each row. The in-memory key stores
    // Morton quadrants; the sixteen grandchildren occupy four 2x2 quadrants.
    fn children(self, parent: u32) -> impl Iterator<Item = u32> {
        let slots: &[u32] = match self {
            Self::Consecutive => &[0, 1, 2, 3],
            Self::Even => &[0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15],
        };
        let first = parent * slots.len() as u32;
        slots.iter().map(move |offset| first + offset)
    }
}

fn par_for_tiles(num_tiles: usize, workers: usize, f: impl Fn(usize) + Sync) {
    if workers <= 1 {
        for t in 0..num_tiles {
            f(t);
        }
    } else {
        let next_t = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(num_tiles) {
                let next_t = &next_t;
                let f = &f;
                scope.spawn(move || {
                    loop {
                        let t = next_t.fetch_add(1, Ordering::Relaxed);
                        if t >= num_tiles {
                            break;
                        }
                        f(t);
                    }
                });
            }
        });
    }
}

impl Directory {
    #[cfg(test)]
    pub(super) fn with_target(
        dataset: &BuiltDataset,
        target: u64,
        zooms: TileZooms,
    ) -> Result<(Self, Placement)> {
        let budget = MemoryBudget::unlimited();
        Self::build(dataset, target, 1, zooms, &budget)
    }

    pub(super) fn build(
        dataset: &BuiltDataset,
        target: u64,
        max_duplicate_tiles: usize,
        zooms: TileZooms,
        budget: &MemoryBudget,
    ) -> Result<(Self, Placement)> {
        let workers = budget.max_workers(worker_count().min(32));
        let n = dataset.features.len();
        let chunk_size = n.div_ceil(workers).max(16_384);

        // Step 1: accumulate per-cell feature weights in parallel.
        let mem_features = dataset.features.as_slice();
        let leaf_weights: FxHashMap<u32, u64> = if workers <= 1 || n <= chunk_size {
            let mut local = FxHashMap::default();
            for (fi, f) in mem_features.iter().enumerate() {
                let key = cell(f.bounds);
                let bytes = 64 + u64::from(f.tag_len) * 16 + dataset.body_weight_bytes(fi);
                *local.entry(key).or_insert(0) += bytes;
            }
            local
        } else {
            let partials: Vec<FxHashMap<u32, u64>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (ci, chunk) in mem_features.chunks(chunk_size).enumerate() {
                    let base = ci * chunk_size;
                    handles.push(scope.spawn(move || {
                        let mut local = FxHashMap::default();
                        for (off, f) in chunk.iter().enumerate() {
                            let fi = base + off;
                            let key = cell(f.bounds);
                            let bytes =
                                64 + u64::from(f.tag_len) * 16 + dataset.body_weight_bytes(fi);
                            *local.entry(key).or_insert(0) += bytes;
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged = FxHashMap::default();
            for map in partials {
                for (k, v) in map {
                    *merged.entry(k).or_insert(0) += v;
                }
            }
            merged
        };

        // Step 2: construct the GOL quadtree directory and lookup mapper.
        let (dir, mapper) =
            TileMapper::build_directory(leaf_weights, target, max_duplicate_tiles, zooms)?;
        let num_tiles = dir.tips.len();

        // Step 3: assign home_tile and per-tile placements (already in strict ascending `fi` order).
        let use_u16_home = num_tiles <= usize::from(u16::MAX);
        let mut home_u16 = if use_u16_home {
            vec![0u16; n]
        } else {
            Vec::new()
        };
        let mut home_u32 = if use_u16_home {
            Vec::new()
        } else {
            vec![0u32; n]
        };
        let mut tile_offsets = vec![0usize; num_tiles + 1];
        let mut tile_placements: Vec<(u32, u16)>;

        if max_duplicate_tiles <= 1 {
            // Compute per-chunk tile counts and home_tile in parallel, then scatter.
            let chunk_counts: Vec<Vec<usize>> = if workers <= 1 || n <= chunk_size {
                let mut counts = vec![0usize; num_tiles];
                if use_u16_home {
                    for (f, h) in mem_features.iter().zip(&mut home_u16) {
                        let t = mapper.find_tile(cell(f.bounds));
                        *h = t as u16;
                        counts[t as usize] += 1;
                    }
                } else {
                    for (f, h) in mem_features.iter().zip(&mut home_u32) {
                        let t = mapper.find_tile(cell(f.bounds));
                        *h = t;
                        counts[t as usize] += 1;
                    }
                }
                vec![counts]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mapper = &mapper;
                    if use_u16_home {
                        for (fchunk, hchunk) in mem_features
                            .chunks(chunk_size)
                            .zip(home_u16.chunks_mut(chunk_size))
                        {
                            handles.push(scope.spawn(move || {
                                let mut counts = vec![0usize; num_tiles];
                                for (f, h) in fchunk.iter().zip(hchunk) {
                                    let t = mapper.find_tile(cell(f.bounds));
                                    *h = t as u16;
                                    counts[t as usize] += 1;
                                }
                                counts
                            }));
                        }
                    } else {
                        for (fchunk, hchunk) in mem_features
                            .chunks(chunk_size)
                            .zip(home_u32.chunks_mut(chunk_size))
                        {
                            handles.push(scope.spawn(move || {
                                let mut counts = vec![0usize; num_tiles];
                                for (f, h) in fchunk.iter().zip(hchunk) {
                                    let t = mapper.find_tile(cell(f.bounds));
                                    *h = t;
                                    counts[t as usize] += 1;
                                }
                                counts
                            }));
                        }
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            };

            // Prefix-sum tile offsets and per-chunk starting cursors.
            for c in &chunk_counts {
                for t in 0..num_tiles {
                    tile_offsets[t + 1] += c[t];
                }
            }
            for t in 0..num_tiles {
                tile_offsets[t + 1] += tile_offsets[t];
            }
            tile_placements = vec![(0u32, 0u16); n];

            // Scatter `fi` into tile_placements preserving strict ascending `fi` order per tile.
            let mut cursor = tile_offsets[..num_tiles].to_vec();
            if use_u16_home {
                for (fi, &t) in home_u16.iter().enumerate() {
                    let pos = cursor[t as usize];
                    tile_placements[pos] = (fi as u32, 0);
                    cursor[t as usize] = pos + 1;
                }
            } else {
                for (fi, &t) in home_u32.iter().enumerate() {
                    let pos = cursor[t as usize];
                    tile_placements[pos] = (fi as u32, 0);
                    cursor[t as usize] = pos + 1;
                }
            }
        } else {
            type DupChunkOut = (Vec<usize>, Vec<(u32, u32, u16)>);
            let assign_chunk = |base: usize,
                                fchunk: &[super::stage::FeatureRec],
                                mut h_u16: Option<&mut [u16]>,
                                mut h_u32: Option<&mut [u32]>|
             -> DupChunkOut {
                let mut counts = vec![0usize; num_tiles];
                let mut local = Vec::new();
                let mut leaves = Vec::with_capacity(max_duplicate_tiles);
                let mut placed = Vec::with_capacity(max_duplicate_tiles);
                for (off, f) in fchunk.iter().enumerate() {
                    let fi = (base + off) as u32;
                    let chosen_home = mapper.place(f.bounds, &mut leaves, &mut placed);
                    for &(t, dup) in &placed {
                        counts[t as usize] += 1;
                        local.push((t, fi, dup));
                    }
                    if let Some(ref mut slice) = h_u16 {
                        slice[off] = chosen_home as u16;
                    } else if let Some(ref mut slice) = h_u32 {
                        slice[off] = chosen_home;
                    }
                }
                (counts, local)
            };

            let parts: Vec<DupChunkOut> = if workers <= 1 || n <= chunk_size {
                vec![assign_chunk(
                    0,
                    mem_features,
                    use_u16_home.then_some(home_u16.as_mut_slice()),
                    (!use_u16_home).then_some(home_u32.as_mut_slice()),
                )]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let assign = &assign_chunk;
                    if use_u16_home {
                        for (ci, (fchunk, hchunk)) in mem_features
                            .chunks(chunk_size)
                            .zip(home_u16.chunks_mut(chunk_size))
                            .enumerate()
                        {
                            let base = ci * chunk_size;
                            handles.push(
                                scope.spawn(move || assign(base, fchunk, Some(hchunk), None)),
                            );
                        }
                    } else {
                        for (ci, (fchunk, hchunk)) in mem_features
                            .chunks(chunk_size)
                            .zip(home_u32.chunks_mut(chunk_size))
                            .enumerate()
                        {
                            let base = ci * chunk_size;
                            handles.push(
                                scope.spawn(move || assign(base, fchunk, None, Some(hchunk))),
                            );
                        }
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            };

            for (counts, _) in &parts {
                for t in 0..num_tiles {
                    tile_offsets[t + 1] += counts[t];
                }
            }
            for t in 0..num_tiles {
                tile_offsets[t + 1] += tile_offsets[t];
            }
            let total_placements = tile_offsets[num_tiles];
            tile_placements = vec![(0u32, 0u16); total_placements];
            let mut cursor = tile_offsets[..num_tiles].to_vec();
            for (_, local) in parts {
                for (t, fi, dup) in local {
                    let pos = cursor[t as usize];
                    tile_placements[pos] = (fi, dup);
                    cursor[t as usize] = pos + 1;
                }
            }
        }

        let home_tile = if use_u16_home {
            HomeTile::U16 {
                tile_idx: home_u16,
                tips: dir.tips.clone(),
            }
        } else {
            HomeTile::U32 {
                tile_idx: home_u32,
                tips: dir.tips.clone(),
            }
        };

        // Step 4: identify cross-tile exports in parallel into a compact bitset (1 bit/feature).
        let is_exported_words = n.div_ceil(64);
        let is_exported: Vec<AtomicU64> =
            (0..is_exported_words).map(|_| AtomicU64::new(0)).collect();
        let mark_exported = |fi: usize| {
            let word = &is_exported[fi >> 6];
            let mask = 1u64 << (fi & 63);
            if (word.load(Ordering::Relaxed) & mask) == 0 {
                word.fetch_or(mask, Ordering::Relaxed);
            }
        };
        let mark_tile_exports = |t: usize| {
            let slice = &tile_placements[tile_offsets[t]..tile_offsets[t + 1]];
            for &(fi, _) in slice {
                let i = fi as usize;
                if i >= dataset.rel_base {
                    for &(child_fi, _) in dataset.rel_members(i) {
                        if home_tile.tile_idx(child_fi as usize) != t {
                            mark_exported(child_fi as usize);
                        }
                    }
                }
                if dataset.flags[i] & 4 != 0 {
                    for &parent_fi in dataset.parent_links(i) {
                        if home_tile.tile_idx(parent_fi as usize) != t {
                            mark_exported(parent_fi as usize);
                        }
                    }
                }
                if i >= dataset.way_base && i < dataset.rel_base && dataset.flags[i] & 32 != 0 {
                    for &node_fi in dataset.way_fnodes(i) {
                        if home_tile.tile_idx(node_fi as usize) != t {
                            mark_exported(node_fi as usize);
                        }
                    }
                }
            }
        };

        if num_tiles > 1 {
            par_for_tiles(num_tiles, workers, mark_tile_exports);
        }

        // Step 5: build compact BitRank over exported features and assign deterministic
        // per-tile `tex` indices in ascending `feat_idx` order (15x-25x less RAM than Vec<u32>).
        let export_rank = BitRank::from_atomic_bitset(is_exported)?;
        let total_exports = export_rank.total_features();
        let tex_atomic: Vec<AtomicU32> = (0..total_exports).map(|_| AtomicU32::new(0)).collect();
        let assign_tile_tex = |t: usize| {
            let slice = &tile_placements[tile_offsets[t]..tile_offsets[t + 1]];
            let mut next_tex = 0u32;
            for &(fi, _) in slice {
                let i = fi as usize;
                if home_tile.tile_idx(i) == t {
                    let slot = export_rank.get(u64::from(fi));
                    if slot != u32::MAX {
                        tex_atomic[slot as usize].store(next_tex, Ordering::Relaxed);
                        next_tex += 1;
                    }
                }
            }
        };

        if total_exports > 0 && num_tiles > 1 {
            par_for_tiles(num_tiles, workers, assign_tile_tex);
        }
        let tex_values: Vec<u32> = tex_atomic.into_iter().map(AtomicU32::into_inner).collect();

        Ok((
            dir,
            Placement {
                home_tile,
                export_rank,
                tex_values,
                tile_placements,
                tile_offsets,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn branch(
        &mut self,
        key: u32,
        slot: usize,
        weights: &FxHashMap<u32, u64>,
        target: u64,
        key_to_tile: &mut FxHashMap<u32, u32>,
        has_children: &mut FxHashSet<u32>,
        zooms: TileZooms,
    ) {
        let mut mask = 0u32;
        if weights.get(&key).copied().unwrap_or(0) > target {
            for (slot, child_key) in zooms.children(key).enumerate() {
                if weights.contains_key(&child_key) {
                    mask |= 1 << slot;
                }
            }
        }
        let entry = if key == 1 || mask == 0 {
            slot
        } else {
            let entry = self.words.len();
            self.words[slot] = ((entry - slot) * 4) as u32 | 1;
            self.words.extend([0, 0]);
            entry
        };
        let tile_idx = self.tips.len() as u32;
        key_to_tile.insert(key, tile_idx);
        self.tips.push(entry as u32);
        let zoom = key.ilog2() / 2;
        self.zooms |= 1 << zoom;
        if mask != 0 {
            has_children.insert(key);
            self.words[entry + 1] = mask;
            let mut child = self.words.len();
            self.words.resize(child + mask.count_ones() as usize, 0);
            for (slot, child_key) in zooms.children(key).enumerate() {
                if mask & (1 << slot) != 0 {
                    self.branch(
                        child_key,
                        child,
                        weights,
                        target,
                        key_to_tile,
                        has_children,
                        zooms,
                    );
                    child += 1;
                }
            }
        }
    }
}
