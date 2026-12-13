//! Stage 6: Quadtree Directory, compact `home_tile` & export placement, unified wide/split
//! sub-bucket scatter, and pipelined parallel Morton tile encoding straight into `.gol`.
use super::{
    codec::{
        BM_COORDS, BM_FNODES, BM_MEMBERS, BM_PARENTS, BM_POINT, BM_TAGS, BM_TEX, FrameDecompressor,
        FrameDesc, FrameStreamReader, LazySpillPool, RawRole, ReadRelBuf, SpatialPartition,
        decode_node_frame_zero_copy, decode_way_frame_zero_copy, decode_way_meta_frame,
        for_each_raw_member, index_frames, read_uvarint_slice, write_bucket_rec,
    },
    parallel::{par_try_collect_n, par_try_run_n},
    progress,
};
use crate::build::{
    BuildOptions, TileZooms,
    dictionary::Dictionary,
    directory::TileMapper,
    encode::{
        InlineFeature, InlineRelMember, InlineRole, InlineTileScratch,
        tile_from_inline_with_scratch,
    },
    pbf,
    spill::{BitRank, MemoryBudget},
    store::StoreStreamWriter,
    strings::FxHashMap,
};
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::Read,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

const MAX_WRITERS_PER_WAVE: usize = 400;

// ---------------------------------------------------------------------------
// Compact Placement, Parent, and Export Indexes
// ---------------------------------------------------------------------------

enum HomeTiles {
    U16(Vec<AtomicU16>),
    U32(Vec<AtomicU32>),
}

impl HomeTiles {
    fn new(total_features: usize, num_tiles: usize) -> Self {
        if num_tiles <= usize::from(u16::MAX) {
            Self::U16((0..total_features).map(|_| AtomicU16::new(0)).collect())
        } else {
            Self::U32((0..total_features).map(|_| AtomicU32::new(0)).collect())
        }
    }

    #[inline]
    fn set(&self, fi: usize, home_t: u32) {
        match self {
            Self::U16(v) => v[fi].store(home_t as u16, Ordering::Relaxed),
            Self::U32(v) => v[fi].store(home_t, Ordering::Relaxed),
        }
    }

    #[inline]
    fn get(&self, fi: usize) -> u32 {
        match self {
            Self::U16(v) => u32::from(v[fi].load(Ordering::Relaxed)),
            Self::U32(v) => v[fi].load(Ordering::Relaxed),
        }
    }
}

struct ParentIndex<'a> {
    pairs: &'a [(u32, u32)],
    has_parent: &'a [u64],
}

impl ParentIndex<'_> {
    #[inline]
    fn lookup(&self, fi: u32, out: &mut Vec<u32>) {
        out.clear();
        let i = fi as usize;
        if ((self.has_parent[i >> 6] >> (i & 63)) & 1) == 0 {
            return;
        }
        let mut p = self.pairs.partition_point(|&(c, _)| c < fi);
        while p < self.pairs.len() && self.pairs[p].0 == fi {
            out.push(self.pairs[p].1);
            p += 1;
        }
    }
}

struct ExportIndex<'a> {
    rank: &'a BitRank,
    tex_values: &'a [u32],
    home_tiles: &'a HomeTiles,
    tips: &'a [u32],
}

impl ExportIndex<'_> {
    #[inline]
    fn home_tex(&self, fi: u32) -> u32 {
        let slot = self.rank.get(u64::from(fi));
        if slot != u32::MAX {
            self.tex_values[slot as usize]
        } else {
            u32::MAX
        }
    }

    #[inline]
    fn foreign_target(&self, feat_idx: u32) -> Result<(u32, u32)> {
        let i = feat_idx as usize;
        let slot = self.rank.get(u64::from(feat_idx));
        ensure!(
            slot != u32::MAX,
            "missing export index for foreign target feature {feat_idx}"
        );
        let ht = self.home_tiles.get(i) as usize;
        Ok((self.tips[ht], self.tex_values[slot as usize]))
    }
}

// ---------------------------------------------------------------------------
// Spatial Groups & ChunkArena
// ---------------------------------------------------------------------------

struct SpatialGroup {
    start_tile: usize,
    end_tile: usize,
    sbs: Vec<usize>,
    est_bytes: u64,
    sub_start: usize,
    sub_end: usize,
}

struct SpatialGroupPlan {
    groups: Vec<SpatialGroup>,
    sub_ranges: Vec<(usize, usize)>,
    tile_to_sub: Vec<usize>,
    direct_ram_groups: usize,
    split_groups: usize,
}

fn build_spatial_groups(
    sp: &SpatialPartition,
    mapper: &TileMapper,
    tile_est_bytes: &[u64],
    target_bucket_bytes: u64,
) -> Result<SpatialGroupPlan> {
    let num_tiles = tile_est_bytes.len();
    let mut raw_groups: Vec<SpatialGroup> = Vec::new();
    let mut sb_claimed = vec![false; sp.num_buckets];
    let mut t_cur = 0usize;
    while t_cur < num_tiles {
        let key = mapper.tile_keys[t_cur];
        if let Some(sb) = sp.leaf_of_tile(key) {
            let start_t = t_cur;
            let mut est = tile_est_bytes[t_cur];
            t_cur += 1;
            while t_cur < num_tiles && sp.leaf_of_tile(mapper.tile_keys[t_cur]) == Some(sb) {
                est += tile_est_bytes[t_cur];
                t_cur += 1;
            }
            ensure!(
                !sb_claimed[sb],
                "spatial bucket {sb} claimed by multiple directory subtrees"
            );
            sb_claimed[sb] = true;
            raw_groups.push(SpatialGroup {
                start_tile: start_t,
                end_tile: t_cur,
                sbs: vec![sb],
                est_bytes: est,
                sub_start: 0,
                sub_end: 0,
            });
        } else if mapper.tile_has_children(t_cur) {
            raw_groups.push(SpatialGroup {
                start_tile: t_cur,
                end_tile: t_cur + 1,
                sbs: Vec::new(),
                est_bytes: tile_est_bytes[t_cur],
                sub_start: 0,
                sub_end: 0,
            });
            t_cur += 1;
        } else {
            let sbs = sp.leaves_under_tile(key);
            for &sb in &sbs {
                ensure!(
                    !sb_claimed[sb],
                    "spatial bucket {sb} claimed by multiple directory tiles"
                );
                sb_claimed[sb] = true;
            }
            raw_groups.push(SpatialGroup {
                start_tile: t_cur,
                end_tile: t_cur + 1,
                sbs,
                est_bytes: tile_est_bytes[t_cur],
                sub_start: 0,
                sub_end: 0,
            });
            t_cur += 1;
        }
    }

    // Coalesce adjacent small groups that fit together within `target_bucket_bytes`.
    let mut groups: Vec<SpatialGroup> = Vec::with_capacity(raw_groups.len());
    for g in raw_groups {
        if let Some(prev) = groups.last_mut()
            && prev.est_bytes.saturating_add(g.est_bytes) <= target_bucket_bytes
        {
            prev.end_tile = g.end_tile;
            prev.sbs.extend_from_slice(&g.sbs);
            prev.est_bytes += g.est_bytes;
        } else {
            groups.push(g);
        }
    }

    let mut sub_ranges: Vec<(usize, usize)> = Vec::new();
    let mut tile_to_sub = vec![0usize; num_tiles];
    let mut direct_ram_groups = 0usize;
    let mut split_groups = 0usize;
    for g in &mut groups {
        g.sub_start = sub_ranges.len();
        let local_tiles = g.end_tile - g.start_tile;
        if g.est_bytes <= target_bucket_bytes || local_tiles <= 1 {
            sub_ranges.push((g.start_tile, g.end_tile));
            direct_ram_groups += 1;
        } else {
            split_groups += 1;
            let mut b_start = g.start_tile;
            let mut b_bytes = 0u64;
            for (t, &tb) in tile_est_bytes
                .iter()
                .enumerate()
                .take(g.end_tile)
                .skip(g.start_tile)
            {
                if t > b_start && (b_bytes + tb > target_bucket_bytes) {
                    sub_ranges.push((b_start, t));
                    b_start = t;
                    b_bytes = tb;
                } else {
                    b_bytes += tb;
                }
            }
            if b_start < g.end_tile {
                sub_ranges.push((b_start, g.end_tile));
            }
        }
        g.sub_end = sub_ranges.len();
        for (si, &(s, e)) in sub_ranges
            .iter()
            .enumerate()
            .take(g.sub_end)
            .skip(g.sub_start)
        {
            for slot in &mut tile_to_sub[s..e] {
                *slot = si;
            }
        }
    }
    Ok(SpatialGroupPlan {
        groups,
        sub_ranges,
        tile_to_sub,
        direct_ram_groups,
        split_groups,
    })
}

#[inline]
fn checked_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| anyhow::anyhow!("Stage 6 arena {what} exceeds 4 GiB"))
}

struct Stage6Ctx<'a> {
    way_base: u32,
    node_rank: &'a BitRank,
    mapper: &'a TileMapper,
    parents: &'a ParentIndex<'a>,
    exports: &'a ExportIndex<'a>,
    max_dup: usize,
    budget: &'a MemoryBudget,
    workers: usize,
}

impl Stage6Ctx<'_> {
    #[inline]
    fn place_feature(
        &self,
        feat_idx: u32,
        flags: u16,
        bounds: [i32; 4],
        leaves: &mut Vec<(u32, [i32; 4])>,
        places: &mut Vec<(u32, u16)>,
        feat_parents: &mut Vec<u32>,
    ) -> (u32, u16, u32) {
        self.parents.lookup(feat_idx, feat_parents);
        let home_t = self.mapper.place(bounds, leaves, places);
        let base_flags = flags | if !feat_parents.is_empty() { 4 } else { 0 };
        let home_tex = self.exports.home_tex(feat_idx);
        (home_t, base_flags, home_tex)
    }
}

struct ArenaSlot {
    feat_idx: u32,
    obj_id: i64,
    flags: u16,
    bounds: [i32; 4],
    tex: u32,
    /// `u32::MAX` => slice into `ChunkArena::blob`; otherwise index into `ChunkArena::frames`.
    frame_idx: u32,
    tag_start: u32,
    tag_end: u32,
    coord_start: u32,
    coord_end: u32,
    fnode_start: u32,
    fnode_end: u32,
    parent_start: u32,
    parent_end: u32,
    mem_start: u32,
    mem_end: u32,
}

enum ArenaRole {
    Code(u16),
    Local(u32, u32),
}

struct ArenaMember {
    child_feat_idx: u32,
    role: ArenaRole,
}

struct ChunkArena {
    frames: Vec<Vec<u8>>,
    blob: Vec<u8>,
    fnodes: Vec<u32>,
    parents: Vec<u32>,
    members: Vec<ArenaMember>,
    by_tile: Vec<Vec<ArenaSlot>>,
}

impl ChunkArena {
    fn new(local_tiles: usize) -> Self {
        Self {
            frames: Vec::new(),
            blob: Vec::new(),
            fnodes: Vec::new(),
            parents: Vec::new(),
            members: Vec::new(),
            by_tile: (0..local_tiles).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    fn next_frame_idx(&self) -> Result<u32> {
        let idx = checked_u32(self.frames.len(), "frame count")?;
        ensure!(
            idx != u32::MAX,
            "Stage 6 arena frame count exceeds u32::MAX"
        );
        Ok(idx)
    }

    #[inline]
    fn push_frame(&mut self, frame: Vec<u8>) {
        self.frames.push(frame);
    }

    fn push_members_from_raw(
        &mut self,
        bytes: &[u8],
        pos: &mut usize,
        count: usize,
    ) -> Result<(u32, u32)> {
        let mem_start = checked_u32(self.members.len(), "members")?;
        if count > 0 {
            for_each_raw_member(bytes, pos, count, |child_feat_idx, role| {
                let role = match role {
                    RawRole::Code(c) => ArenaRole::Code(c),
                    RawRole::Local(slice) => {
                        let _ = std::str::from_utf8(slice)?;
                        let s = checked_u32(self.blob.len(), "blob")?;
                        self.blob.extend_from_slice(slice);
                        let e = checked_u32(self.blob.len(), "blob")?;
                        ArenaRole::Local(s, e)
                    }
                };
                self.members.push(ArenaMember {
                    child_feat_idx,
                    role,
                });
                Ok(())
            })?;
        }
        Ok((mem_start, checked_u32(self.members.len(), "members")?))
    }

    #[allow(clippy::too_many_arguments)]
    fn push_placed_slots(
        &mut self,
        template: ArenaSlot,
        home_t: u32,
        home_tex: u32,
        places: &[(u32, u16)],
        start_tile: usize,
        end_tile: usize,
    ) -> Result<()> {
        for &(t, dup) in places {
            let tu = t as usize;
            ensure!(
                tu >= start_tile && tu < end_tile,
                "spatial pre-bucket invariant violated: tile {tu} outside [{start_tile}, {end_tile})"
            );
            self.by_tile[tu - start_tile].push(ArenaSlot {
                flags: template.flags | dup,
                tex: if t == home_t { home_tex } else { u32::MAX },
                ..template
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_frame_feat(
        &mut self,
        frame_idx: u32,
        feat_idx: u32,
        obj_id: i64,
        base_flags: u16,
        bounds: [i32; 4],
        home_t: u32,
        home_tex: u32,
        places: &[(u32, u16)],
        start_tile: usize,
        end_tile: usize,
        tag_start: u32,
        tag_end: u32,
        coord_start: u32,
        coord_end: u32,
        fnodes: &[u32],
        parents: &[u32],
    ) -> Result<()> {
        let fnode_start = checked_u32(self.fnodes.len(), "fnodes")?;
        self.fnodes.extend_from_slice(fnodes);
        let fnode_end = checked_u32(self.fnodes.len(), "fnodes")?;
        let parent_start = checked_u32(self.parents.len(), "parents")?;
        self.parents.extend_from_slice(parents);
        let parent_end = checked_u32(self.parents.len(), "parents")?;
        self.push_placed_slots(
            ArenaSlot {
                feat_idx,
                obj_id,
                flags: base_flags,
                bounds,
                tex: u32::MAX,
                frame_idx,
                tag_start,
                tag_end,
                coord_start,
                coord_end,
                fnode_start,
                fnode_end,
                parent_start,
                parent_end,
                mem_start: 0,
                mem_end: 0,
            },
            home_t,
            home_tex,
            places,
            start_tile,
            end_tile,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_rel_buf(
        &mut self,
        rb: &ReadRelBuf,
        base_flags: u16,
        home_t: u32,
        home_tex: u32,
        places: &[(u32, u16)],
        start_tile: usize,
        end_tile: usize,
        parents: &[u32],
    ) -> Result<()> {
        let tag_start = checked_u32(self.blob.len(), "blob")?;
        self.blob.extend_from_slice(&rb.tags);
        let tag_end = checked_u32(self.blob.len(), "blob")?;

        let parent_start = checked_u32(self.parents.len(), "parents")?;
        self.parents.extend_from_slice(parents);
        let parent_end = checked_u32(self.parents.len(), "parents")?;

        let mut pos = 0usize;
        let (mem_start, mem_end) =
            self.push_members_from_raw(&rb.member_raw, &mut pos, rb.member_count as usize)?;

        self.push_placed_slots(
            ArenaSlot {
                feat_idx: rb.feat_idx,
                obj_id: rb.obj_id,
                flags: base_flags,
                bounds: rb.bounds,
                tex: u32::MAX,
                frame_idx: u32::MAX,
                tag_start,
                tag_end,
                coord_start: 0,
                coord_end: 0,
                fnode_start: 0,
                fnode_end: 0,
                parent_start,
                parent_end,
                mem_start,
                mem_end,
            },
            home_t,
            home_tex,
            places,
            start_tile,
            end_tile,
        )
    }

    fn push_bucket_bytes(&mut self, bytes: &[u8], start_tile: usize) -> Result<()> {
        let mut pos = 0usize;
        while pos < bytes.len() {
            let t = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let feat_idx = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            let obj_id = i64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
            let flags = u16::from_le_bytes(bytes[pos + 16..pos + 18].try_into().unwrap());
            let mask = bytes[pos + 18];
            pos += 19;

            let x1 = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let y1 = i32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            let bounds = if (mask & BM_POINT) != 0 {
                [x1, y1, x1, y1]
            } else {
                let x2 = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let y2 = i32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                pos += 8;
                [x1, y1, x2, y2]
            };

            let tex = if (mask & BM_TEX) != 0 {
                let v = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                pos += 4;
                v
            } else {
                u32::MAX
            };

            let (tag_start, tag_end) = if (mask & BM_TAGS) != 0 {
                let len = read_uvarint_slice(bytes, &mut pos) as usize;
                let s = checked_u32(self.blob.len(), "blob")?;
                self.blob.extend_from_slice(&bytes[pos..pos + len]);
                let e = checked_u32(self.blob.len(), "blob")?;
                pos += len;
                (s, e)
            } else {
                (0, 0)
            };

            let (coord_start, coord_end) = if (mask & BM_COORDS) != 0 {
                let len = read_uvarint_slice(bytes, &mut pos) as usize;
                let s = checked_u32(self.blob.len(), "blob")?;
                self.blob.extend_from_slice(&bytes[pos..pos + len]);
                let e = checked_u32(self.blob.len(), "blob")?;
                pos += len;
                (s, e)
            } else {
                (0, 0)
            };

            let fnode_start = checked_u32(self.fnodes.len(), "fnodes")?;
            if (mask & BM_FNODES) != 0 {
                let cnt = read_uvarint_slice(bytes, &mut pos) as usize;
                for _ in 0..cnt {
                    self.fnodes
                        .push(u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
                    pos += 4;
                }
            }
            let fnode_end = checked_u32(self.fnodes.len(), "fnodes")?;

            let parent_start = checked_u32(self.parents.len(), "parents")?;
            if (mask & BM_PARENTS) != 0 {
                let cnt = read_uvarint_slice(bytes, &mut pos) as usize;
                for _ in 0..cnt {
                    self.parents
                        .push(u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
                    pos += 4;
                }
            }
            let parent_end = checked_u32(self.parents.len(), "parents")?;

            let (mem_start, mem_end) = if (mask & BM_MEMBERS) != 0 {
                let cnt = read_uvarint_slice(bytes, &mut pos) as usize;
                self.push_members_from_raw(bytes, &mut pos, cnt)?
            } else {
                (0, 0)
            };

            let local_t = t - start_tile;
            self.by_tile[local_t].push(ArenaSlot {
                feat_idx,
                obj_id,
                flags,
                bounds,
                tex,
                frame_idx: u32::MAX,
                tag_start,
                tag_end,
                coord_start,
                coord_end,
                fnode_start,
                fnode_end,
                parent_start,
                parent_end,
                mem_start,
                mem_end,
            });
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_from_arenas(
    arenas: &[ChunkArena],
    lt: usize,
    tip: u32,
    dict: &Dictionary,
    exports: &ExportIndex<'_>,
    options: BuildOptions,
    reuse_buf: Vec<u8>,
    tile_scratch: &mut InlineTileScratch,
    mem_ranges: &mut Vec<(usize, usize)>,
) -> Result<Vec<u8>> {
    let mut total_feats = 0usize;
    let mut total_mems = 0usize;
    for a in arenas {
        let slots = &a.by_tile[lt];
        total_feats += slots.len();
        for s in slots {
            total_mems += (s.mem_end - s.mem_start) as usize;
        }
    }
    let mut rel_members: Vec<InlineRelMember<'_>> = Vec::with_capacity(total_mems);
    mem_ranges.clear();
    mem_ranges.reserve(total_feats);
    for a in arenas {
        for s in &a.by_tile[lt] {
            let ms = rel_members.len();
            for m in &a.members[s.mem_start as usize..s.mem_end as usize] {
                let role = match m.role {
                    ArenaRole::Code(c) => InlineRole::Code(c),
                    ArenaRole::Local(bs, be) => {
                        InlineRole::Local(std::str::from_utf8(&a.blob[bs as usize..be as usize])?)
                    }
                };
                rel_members.push(InlineRelMember {
                    child_feat_idx: m.child_feat_idx,
                    role,
                });
            }
            mem_ranges.push((ms, rel_members.len()));
        }
    }
    let mut entries: Vec<InlineFeature<'_>> = Vec::with_capacity(total_feats);
    let mut idx = 0usize;
    for a in arenas {
        for s in &a.by_tile[lt] {
            let (ms, me) = mem_ranges[idx];
            idx += 1;
            let src: &[u8] = if s.frame_idx == u32::MAX {
                &a.blob
            } else {
                &a.frames[s.frame_idx as usize]
            };
            entries.push(InlineFeature {
                feat_idx: s.feat_idx,
                obj_id: s.obj_id,
                flags: s.flags,
                bounds: s.bounds,
                tex: s.tex,
                tags: &src[s.tag_start as usize..s.tag_end as usize],
                way_coords: &src[s.coord_start as usize..s.coord_end as usize],
                way_fnodes: &a.fnodes[s.fnode_start as usize..s.fnode_end as usize],
                parent_links: &a.parents[s.parent_start as usize..s.parent_end as usize],
                rel_members: &rel_members[ms..me],
            });
        }
    }
    tile_from_inline_with_scratch(
        &entries,
        tip,
        dict,
        &|fi| exports.foreign_target(fi),
        options.rtree_branch_fanout,
        options.rtree_leaf_size,
        reuse_buf,
        tile_scratch,
    )
}

// ---------------------------------------------------------------------------
// Unified Zero-Copy Sub-Bucket Scatter (shared by Stage 6c & Stage 6d Split)
// ---------------------------------------------------------------------------

fn read_spill_bytes_keep_or_take(
    budget: &MemoryBudget,
    name: &str,
    remove: bool,
) -> Result<Vec<u8>> {
    if remove {
        budget.take_spill_bytes(name)
    } else {
        let mut rdr = budget.open_spill_read(name)?;
        let mut out = Vec::with_capacity(budget.spill_len(name) as usize);
        rdr.read_to_end(&mut out)?;
        Ok(out)
    }
}

fn load_indexed_blobs(
    names: &[String],
    budget: &MemoryBudget,
    remove: bool,
) -> Result<(Vec<Vec<u8>>, Vec<FrameDesc>)> {
    let mut blobs = Vec::with_capacity(names.len());
    let mut descs = Vec::new();
    for name in names {
        let blob = read_spill_bytes_keep_or_take(budget, name, remove)?;
        let bidx = blobs.len() as u32;
        index_frames(&blob, bidx, &mut descs)?;
        blobs.push(blob);
    }
    Ok((blobs, descs))
}

/// Scatter a wave of sub-buckets `[s_lo..s_hi)` from spatial bucket files (`way_names`,
/// `node_names`, `rel_names`) into `{out_prefix}_{sub}.spill` in parallel using zero-copy
/// frame decoding. Shared by Stage 6c wide-only scatter and Stage 6d `Split` groups.
#[allow(clippy::too_many_arguments)]
fn scatter_sbs_wave(
    s_lo: usize,
    s_hi: usize,
    is_last: bool,
    out_prefix: &str,
    way_names: &[String],
    node_names: &[String],
    rel_names: &[String],
    tile_to_sub: &[usize],
    ctx: &Stage6Ctx<'_>,
) -> Result<Vec<Option<String>>> {
    let w_cnt = s_hi - s_lo;
    let writer_buf = (16 * 1024 * 1024 / w_cnt.max(1)).clamp(8 * 1024, 128 * 1024);
    let sub_pool = LazySpillPool::new(ctx.budget, out_prefix, w_cnt, s_lo, writer_buf);

    let flush_sub = |lb: usize, buf: &mut Vec<u8>| -> Result<()> {
        if !buf.is_empty() {
            sub_pool.write_all(lb, buf)?;
            buf.clear();
        }
        Ok(())
    };

    #[allow(clippy::too_many_arguments)]
    let scatter_feat = |feat_idx: u32,
                        obj_id: i64,
                        flags: u16,
                        bounds: [i32; 4],
                        tags: &[u8],
                        coords: &[u8],
                        fnodes: &[u32],
                        member_count: u32,
                        member_raw: &[u8],
                        leaves: &mut Vec<(u32, [i32; 4])>,
                        places: &mut Vec<(u32, u16)>,
                        feat_parents: &mut Vec<u32>,
                        rec_enc: &mut Vec<u8>,
                        local_bufs: &mut [Vec<u8>]|
     -> Result<()> {
        let home_t = ctx.mapper.place(bounds, leaves, places);
        let mut any = false;
        for &(t, _) in places.iter() {
            let sub = tile_to_sub[t as usize];
            if sub >= s_lo && sub < s_hi {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(());
        }
        ctx.parents.lookup(feat_idx, feat_parents);
        let base_flags = flags | if !feat_parents.is_empty() { 4 } else { 0 };
        let home_tex = ctx.exports.home_tex(feat_idx);
        for &(t, dup) in places.iter() {
            let sub = tile_to_sub[t as usize];
            if sub >= s_lo && sub < s_hi {
                let lb = sub - s_lo;
                let tex = if t == home_t { home_tex } else { u32::MAX };
                write_bucket_rec(
                    &mut local_bufs[lb],
                    rec_enc,
                    t,
                    feat_idx,
                    obj_id,
                    base_flags | dup,
                    bounds,
                    tex,
                    tags,
                    coords,
                    fnodes,
                    feat_parents,
                    member_count,
                    member_raw,
                )?;
                if local_bufs[lb].len() >= 16384 {
                    flush_sub(lb, &mut local_bufs[lb])?;
                }
            }
        }
        Ok(())
    };

    let (way_blobs, way_descs) = load_indexed_blobs(way_names, ctx.budget, is_last)?;
    let (node_blobs, node_descs) = load_indexed_blobs(node_names, ctx.budget, is_last)?;

    let n_way = way_descs.len();
    let n_node = node_descs.len();
    let n_rel = rel_names.len();
    let total_jobs = n_way + n_node + n_rel;
    if total_jobs > 0 {
        let next_job = AtomicUsize::new(0);
        let way_blobs_ref = way_blobs.as_slice();
        let way_descs_ref = way_descs.as_slice();
        let node_blobs_ref = node_blobs.as_slice();
        let node_descs_ref = node_descs.as_slice();
        par_try_run_n(total_jobs, ctx.workers, || {
            let mut dec = FrameDecompressor::new()?;
            let mut raw = Vec::new();
            let mut fnodes_tmp = Vec::with_capacity(64);
            let mut local_rbuf = ReadRelBuf::new();
            let mut leaves = Vec::with_capacity(ctx.max_dup);
            let mut places = Vec::with_capacity(ctx.max_dup);
            let mut feat_parents = Vec::new();
            let mut rec_enc = Vec::with_capacity(4096);
            let mut local_bufs: Vec<Vec<u8>> = (0..w_cnt).map(|_| Vec::new()).collect();
            loop {
                let job = next_job.fetch_add(1, Ordering::Relaxed);
                if job >= total_jobs {
                    break;
                }
                if job < n_way {
                    let d = &way_descs_ref[job];
                    let payload = &way_blobs_ref[d.blob_idx as usize][d.start..d.end];
                    let slice = dec.decode_or_borrow(
                        payload,
                        d.raw_len as usize,
                        d.comp_len != 0,
                        &mut raw,
                    )?;
                    decode_way_frame_zero_copy(
                        slice,
                        d.meta,
                        ctx.way_base,
                        ctx.node_rank,
                        &mut fnodes_tmp,
                        |fi, oid, fl, bnd, ts, te, cs, ce, fnodes| {
                            scatter_feat(
                                fi,
                                oid,
                                fl,
                                bnd,
                                &slice[ts as usize..te as usize],
                                &slice[cs as usize..ce as usize],
                                fnodes,
                                0,
                                &[],
                                &mut leaves,
                                &mut places,
                                &mut feat_parents,
                                &mut rec_enc,
                                &mut local_bufs,
                            )
                        },
                    )?;
                } else if job < n_way + n_node {
                    let d = &node_descs_ref[job - n_way];
                    let payload = &node_blobs_ref[d.blob_idx as usize][d.start..d.end];
                    let slice = dec.decode_or_borrow(
                        payload,
                        d.raw_len as usize,
                        d.comp_len != 0,
                        &mut raw,
                    )?;
                    decode_node_frame_zero_copy(slice, |fi, oid, fl, bnd, ts, te| {
                        scatter_feat(
                            fi,
                            oid,
                            fl,
                            bnd,
                            &slice[ts as usize..te as usize],
                            &[],
                            &[],
                            0,
                            &[],
                            &mut leaves,
                            &mut places,
                            &mut feat_parents,
                            &mut rec_enc,
                            &mut local_bufs,
                        )
                    })?;
                } else {
                    let rname = &rel_names[job - n_way - n_node];
                    let mut rdr = ctx.budget.open_spill_read(rname)?;
                    while local_rbuf.read_next(&mut rdr)? {
                        scatter_feat(
                            local_rbuf.feat_idx,
                            local_rbuf.obj_id,
                            local_rbuf.flags,
                            local_rbuf.bounds,
                            &local_rbuf.tags,
                            &[],
                            &[],
                            local_rbuf.member_count,
                            &local_rbuf.member_raw,
                            &mut leaves,
                            &mut places,
                            &mut feat_parents,
                            &mut rec_enc,
                            &mut local_bufs,
                        )?;
                    }
                    drop(rdr);
                    if is_last {
                        ctx.budget.remove_file(rname);
                    }
                }
            }
            for (lb, buf) in local_bufs.iter_mut().enumerate() {
                flush_sub(lb, buf)?;
            }
            Ok(())
        })?;
    }

    sub_pool.finish_all()
}

// ---------------------------------------------------------------------------
// Stage 6 Driver
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stage6(
    t0: Instant,
    output: &mut File,
    header: &pbf::Header,
    dictionary: &Dictionary,
    options: BuildOptions,
    zooms: TileZooms,
    sp: &SpatialPartition,
    node_rank: &BitRank,
    way_base: u32,
    total_features: usize,
    leaf_weights: FxHashMap<u32, u64>,
    mut node_sb_names: Vec<Option<String>>,
    mut way_sb_names: Vec<Option<String>>,
    mut way_meta_names: Vec<Option<String>>,
    mut rel_sb_names: Vec<Option<String>>,
    parent_pairs: &[(u32, u32)],
    has_parent: &[u64],
    budget: &MemoryBudget,
    workers: usize,
) -> Result<u32> {
    let parents = ParentIndex {
        pairs: parent_pairs,
        has_parent,
    };

    let (dir, mapper) = TileMapper::build_directory(
        leaf_weights,
        options.target_tile_bytes,
        options.max_duplicate_tiles,
        zooms,
    )?;
    let num_tiles = dir.tips.len();
    progress!(
        t0,
        "Stage 6a: directory built ({num_tiles} tiles, {total_features} total features, {} spatial buckets)",
        sp.num_buckets
    );

    let home_tiles = HomeTiles::new(total_features, num_tiles);
    let tile_est_atomic: Vec<AtomicU64> = (0..num_tiles).map(|_| AtomicU64::new(0)).collect();
    let max_dup = options.max_duplicate_tiles;
    let is_exported: Vec<AtomicU64> = (0..total_features.div_ceil(64))
        .map(|_| AtomicU64::new(0))
        .collect();
    let mark_exported = |fi: usize| {
        let word = &is_exported[fi >> 6];
        let mask = 1u64 << (fi & 63);
        if (word.load(Ordering::Relaxed) & mask) == 0 {
            word.fetch_or(mask, Ordering::Relaxed);
        }
    };

    // Phase 6a-NR: scan `ext_node_sb_*.spill` directly + `ext_rel_sb_*.spill` so every
    // node and relation has its canonical `home_tile` populated before scanning ways.
    let mut nr_jobs: Vec<(u8, u64, String)> = Vec::new();
    for name in node_sb_names.iter().flatten() {
        nr_jobs.push((0, budget.spill_len(name), name.clone()));
    }
    for name in rel_sb_names.iter().flatten() {
        nr_jobs.push((2, budget.spill_len(name), name.clone()));
    }
    nr_jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));

    if !nr_jobs.is_empty() {
        let next_nr = AtomicUsize::new(0);
        let nr_slice = nr_jobs.as_slice();
        par_try_run_n(nr_jobs.len(), workers, || {
            let mut local_est = vec![0u64; num_tiles];
            let mut leaves = Vec::with_capacity(max_dup);
            let mut places = Vec::with_capacity(max_dup);
            let mut local_rbuf = ReadRelBuf::new();
            let mut nf_rdr_opt: Option<FrameStreamReader<_>> = None;
            loop {
                let job = next_nr.fetch_add(1, Ordering::Relaxed);
                if job >= nr_slice.len() {
                    break;
                }
                let (kind, _, ref name) = nr_slice[job];
                if kind == 0 {
                    let rdr = budget.open_spill_read(name)?;
                    let nrdr = match nf_rdr_opt.as_mut() {
                        Some(r) => {
                            r.reset_reader(rdr);
                            r
                        }
                        None => nf_rdr_opt.insert(FrameStreamReader::new(rdr)?),
                    };
                    while let Some((_, frame)) = nrdr.next_frame()? {
                        decode_node_frame_zero_copy(frame, |fi, _, _, bounds, ts, te| {
                            let home_t = mapper.place(bounds, &mut leaves, &mut places);
                            home_tiles.set(fi as usize, home_t);
                            let est = 32u64 + u64::from(te - ts);
                            for &(t, _) in &places {
                                local_est[t as usize] += est;
                            }
                            Ok(())
                        })?;
                    }
                } else {
                    let mut rdr = budget.open_spill_read(name)?;
                    while local_rbuf.read_next(&mut rdr)? {
                        let home_t = mapper.place(local_rbuf.bounds, &mut leaves, &mut places);
                        home_tiles.set(local_rbuf.feat_idx as usize, home_t);
                        let est = 44u64
                            + local_rbuf.tags.len() as u64
                            + local_rbuf.member_raw.len() as u64;
                        for &(t, _) in &places {
                            local_est[t as usize] += est;
                        }
                    }
                }
            }
            for (t, &v) in local_est.iter().enumerate() {
                if v > 0 {
                    tile_est_atomic[t].fetch_add(v, Ordering::Relaxed);
                }
            }
            Ok(())
        })?;
    }
    drop(nr_jobs);

    // Phase 6ab-Ways (FUSED!): ONE compact scan over `ext_way_meta_*.spill` computes way
    // `home_tile`, `tile_est_bytes`, AND marks cross-tile `is_exported` for way `fnodes`/`parents`.
    let mut way_jobs_6ab: Vec<(u64, String)> = way_meta_names
        .iter_mut()
        .filter_map(Option::take)
        .map(|n| (budget.spill_len(&n), n))
        .collect();
    way_jobs_6ab.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    if !way_jobs_6ab.is_empty() {
        let next_w = AtomicUsize::new(0);
        let way_slice = way_jobs_6ab.as_slice();
        let need_exports = num_tiles > 1;
        let check_dup_parents = need_exports && max_dup > 1;
        par_try_run_n(way_jobs_6ab.len(), workers, || {
            let mut local_est = vec![0u64; num_tiles];
            let mut leaves = Vec::with_capacity(max_dup);
            let mut places = Vec::with_capacity(max_dup);
            let mut fnodes = Vec::new();
            let mut feat_parents = Vec::new();
            let mut wrdr_opt: Option<FrameStreamReader<_>> = None;
            loop {
                let idx = next_w.fetch_add(1, Ordering::Relaxed);
                if idx >= way_slice.len() {
                    break;
                }
                let name = &way_slice[idx].1;
                let rdr = budget.open_spill_read(name)?;
                let wrdr = match wrdr_opt.as_mut() {
                    Some(r) => {
                        r.reset_reader(rdr);
                        r
                    }
                    None => wrdr_opt.insert(FrameStreamReader::new(rdr)?),
                };
                while let Some((base_wfi, frame)) = wrdr.next_frame()? {
                    decode_way_meta_frame(
                        frame,
                        base_wfi,
                        node_rank,
                        need_exports,
                        &mut fnodes,
                        |rel_wfi, bounds, est, fnodes_sl| {
                            let wfi = way_base + rel_wfi;
                            let home_t = mapper.place(bounds, &mut leaves, &mut places);
                            home_tiles.set(wfi as usize, home_t);
                            for &(t, _) in &places {
                                local_est[t as usize] += est;
                            }
                            if need_exports {
                                if !check_dup_parents {
                                    for &node_fi in fnodes_sl {
                                        if home_tiles.get(node_fi as usize) != home_t {
                                            mark_exported(node_fi as usize);
                                        }
                                    }
                                } else {
                                    parents.lookup(wfi, &mut feat_parents);
                                    if !feat_parents.is_empty() || !fnodes_sl.is_empty() {
                                        for &(t, _) in &places {
                                            for &parent_fi in &feat_parents {
                                                if home_tiles.get(parent_fi as usize) != t {
                                                    mark_exported(parent_fi as usize);
                                                }
                                            }
                                            for &node_fi in fnodes_sl {
                                                if home_tiles.get(node_fi as usize) != t {
                                                    mark_exported(node_fi as usize);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(())
                        },
                    )?;
                }
                budget.remove_file(name);
            }
            for (t, &v) in local_est.iter().enumerate() {
                if v > 0 {
                    tile_est_atomic[t].fetch_add(v, Ordering::Relaxed);
                }
            }
            Ok(())
        })?;
    }
    drop(way_jobs_6ab);

    let tile_est_bytes: Vec<u64> = tile_est_atomic
        .into_iter()
        .map(|a| a.into_inner())
        .collect();
    progress!(
        t0,
        "Stage 6a done: home tiles, byte estimates & way exports computed (fused)"
    );

    // Phase 6b-Rel: finish remaining cross-tile export marks for parent pairs & relation members.
    if num_tiles > 1 {
        if max_dup <= 1 {
            for &(child_fi, parent_fi) in parent_pairs {
                if home_tiles.get(child_fi as usize) != home_tiles.get(parent_fi as usize) {
                    mark_exported(child_fi as usize);
                    mark_exported(parent_fi as usize);
                }
            }
        } else {
            for &(child_fi, parent_fi) in parent_pairs {
                if child_fi >= way_base {
                    break;
                }
                let nt = home_tiles.get(child_fi as usize);
                if home_tiles.get(parent_fi as usize) != nt {
                    mark_exported(parent_fi as usize);
                }
            }

            let mut rel_jobs_6b: Vec<(u64, String)> = rel_sb_names
                .iter()
                .flatten()
                .map(|n| (budget.spill_len(n), n.clone()))
                .collect();
            rel_jobs_6b.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            if !rel_jobs_6b.is_empty() {
                let next_6b = AtomicUsize::new(0);
                let rel_jobs_ref = rel_jobs_6b.as_slice();
                par_try_run_n(rel_jobs_6b.len(), workers, || {
                    let mut leaves = Vec::with_capacity(max_dup);
                    let mut places = Vec::with_capacity(max_dup);
                    let mut feat_parents = Vec::new();
                    let mut local_rbuf = ReadRelBuf::new();
                    loop {
                        let idx = next_6b.fetch_add(1, Ordering::Relaxed);
                        if idx >= rel_jobs_ref.len() {
                            break;
                        }
                        let mut rdr = budget.open_spill_read(&rel_jobs_ref[idx].1)?;
                        while local_rbuf.read_next(&mut rdr)? {
                            let fi = local_rbuf.feat_idx;
                            parents.lookup(fi, &mut feat_parents);
                            if !feat_parents.is_empty() || local_rbuf.member_count > 0 {
                                let _ = mapper.place(local_rbuf.bounds, &mut leaves, &mut places);
                                for &(t, _) in &places {
                                    for &parent_fi in &feat_parents {
                                        if home_tiles.get(parent_fi as usize) != t {
                                            mark_exported(parent_fi as usize);
                                        }
                                    }
                                    if local_rbuf.member_count > 0 {
                                        let mut pos = 0usize;
                                        for_each_raw_member(
                                            &local_rbuf.member_raw,
                                            &mut pos,
                                            local_rbuf.member_count as usize,
                                            |child_fi, _| {
                                                if home_tiles.get(child_fi as usize) != t {
                                                    mark_exported(child_fi as usize);
                                                }
                                                Ok(())
                                            },
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            }
        }
    }

    // Assign deterministic per-tile `tex` indices in ascending `fi = 0..total_features` order.
    let export_rank = BitRank::from_atomic_bitset(is_exported)?;
    let total_exports = export_rank.total_features();
    let mut tex_values = vec![0u32; total_exports];
    if total_exports > 0 {
        let mut next_tex = vec![0u32; num_tiles];
        for fi in 0..total_features {
            let slot = export_rank.get(fi as u64);
            if slot != u32::MAX {
                let t = home_tiles.get(fi) as usize;
                tex_values[slot as usize] = next_tex[t];
                next_tex[t] += 1;
            }
        }
    }

    let target_bucket_bytes =
        (budget.limit_bytes() / 8).clamp(16 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    let SpatialGroupPlan {
        groups,
        sub_ranges,
        tile_to_sub,
        direct_ram_groups,
        split_groups,
    } = build_spatial_groups(sp, &mapper, &tile_est_bytes, target_bucket_bytes)?;
    let num_subs = sub_ranges.len();

    let tips_ref = dir.tips.clone();
    let exports = ExportIndex {
        rank: &export_rank,
        tex_values: &tex_values,
        home_tiles: &home_tiles,
        tips: &tips_ref,
    };
    let ctx = Stage6Ctx {
        way_base,
        node_rank,
        mapper: &mapper,
        parents: &parents,
        exports: &exports,
        max_dup,
        budget,
        workers,
    };

    let mut store_writer = StoreStreamWriter::begin(output, dir, header, dictionary, options)?;

    // Stage 6c: Wide-Only Scatter! ONLY features in `sp.wide_bucket()` are scattered to
    // `ext_wide_sub_{sub}.spill`; all other features stream straight into RAM in Stage 6d.
    let wide_sb = sp.wide_bucket();
    let wide_way: Vec<String> = way_sb_names[wide_sb].take().into_iter().collect();
    let wide_node: Vec<String> = node_sb_names[wide_sb].take().into_iter().collect();
    let wide_rel: Vec<String> = rel_sb_names[wide_sb].take().into_iter().collect();
    let mut wide_sub_names: Vec<Option<String>> = vec![None; num_subs];

    if !wide_node.is_empty() || !wide_way.is_empty() || !wide_rel.is_empty() {
        let wide_waves = num_subs.div_ceil(MAX_WRITERS_PER_WAVE).max(1);
        progress!(
            t0,
            "Stage 6c: wide-only scatter into {num_subs} sub-buckets ({wide_waves} waves, {total_exports} exports)"
        );
        for wave_idx in 0..wide_waves {
            let s_lo = wave_idx * MAX_WRITERS_PER_WAVE;
            let s_hi = (s_lo + MAX_WRITERS_PER_WAVE).min(num_subs);
            let is_last = wave_idx + 1 == wide_waves;
            let wave_names = scatter_sbs_wave(
                s_lo,
                s_hi,
                is_last,
                "ext_wide_sub",
                &wide_way,
                &wide_node,
                &wide_rel,
                &tile_to_sub,
                &ctx,
            )?;
            for (lb, name) in wave_names.into_iter().enumerate() {
                wide_sub_names[s_lo + lb] = name;
            }
        }
    } else {
        progress!(
            t0,
            "Stage 6c: wide bucket empty (0 bytes scattered, {total_exports} exports)"
        );
    }

    // Stage 6d: Pipelined Morton `SpatialGroup` Encoding!
    progress!(
        t0,
        "Stage 6d: encoding {} spatial groups ({direct_ram_groups} direct-to-RAM, {split_groups} locally split, {num_subs} total sub-buckets)",
        groups.len()
    );

    enum PrefetchedGroup {
        Direct {
            start_tile: usize,
            end_tile: usize,
            way_blobs: Vec<Vec<u8>>,
            way_descs: Vec<FrameDesc>,
            node_blobs: Vec<Vec<u8>>,
            node_descs: Vec<FrameDesc>,
            rel_blobs: Vec<Vec<u8>>,
            wide_bytes: Vec<u8>,
        },
        Split {
            sub_start: usize,
            sub_end: usize,
            g_way_names: Vec<String>,
            g_node_names: Vec<String>,
            g_rel_names: Vec<String>,
            g_wide_subs: Vec<Option<String>>,
        },
    }

    let prepare_group = |g: &SpatialGroup,
                         way_sb_names: &mut [Option<String>],
                         node_sb_names: &mut [Option<String>],
                         rel_sb_names: &mut [Option<String>],
                         wide_sub_names: &mut [Option<String>]|
     -> Result<PrefetchedGroup> {
        let mut g_way_names = Vec::new();
        let mut g_node_names = Vec::new();
        let mut g_rel_names = Vec::new();
        for &s in &g.sbs {
            if let Some(n) = way_sb_names[s].take() {
                g_way_names.push(n);
            }
            if let Some(n) = node_sb_names[s].take() {
                g_node_names.push(n);
            }
            if let Some(n) = rel_sb_names[s].take() {
                g_rel_names.push(n);
            }
        }
        if g.sub_end - g.sub_start == 1 {
            let (way_blobs, way_descs) = load_indexed_blobs(&g_way_names, budget, true)?;
            let (node_blobs, node_descs) = load_indexed_blobs(&g_node_names, budget, true)?;
            let mut rel_blobs = Vec::with_capacity(g_rel_names.len());
            for rname in &g_rel_names {
                rel_blobs.push(budget.take_spill_bytes(rname)?);
            }
            let wide_bytes = if let Some(wsub) = wide_sub_names[g.sub_start].take() {
                budget.take_spill_bytes(&wsub)?
            } else {
                Vec::new()
            };
            Ok(PrefetchedGroup::Direct {
                start_tile: g.start_tile,
                end_tile: g.end_tile,
                way_blobs,
                way_descs,
                node_blobs,
                node_descs,
                rel_blobs,
                wide_bytes,
            })
        } else {
            let g_wide_subs: Vec<Option<String>> = wide_sub_names[g.sub_start..g.sub_end]
                .iter_mut()
                .map(Option::take)
                .collect();
            Ok(PrefetchedGroup::Split {
                sub_start: g.sub_start,
                sub_end: g.sub_end,
                g_way_names,
                g_node_names,
                g_rel_names,
                g_wide_subs,
            })
        }
    };

    let ctx_ref = &ctx;
    let decode_direct_group_to_arenas = |start_tile: usize,
                                         end_tile: usize,
                                         way_blobs: Vec<Vec<u8>>,
                                         way_descs: Vec<FrameDesc>,
                                         node_blobs: Vec<Vec<u8>>,
                                         node_descs: Vec<FrameDesc>,
                                         rel_blobs: Vec<Vec<u8>>,
                                         wide_bytes: Vec<u8>|
     -> Result<Vec<ChunkArena>> {
        let local_tiles = end_tile - start_tile;
        let n_way = way_descs.len();
        let n_node = node_descs.len();
        let n_rel = rel_blobs.len();
        let has_wide = usize::from(!wide_bytes.is_empty());
        let total_jobs = n_way + n_node + n_rel + has_wide;
        if total_jobs == 0 {
            return Ok(Vec::new());
        }
        let way_blobs_ref = way_blobs.as_slice();
        let way_ref = way_descs.as_slice();
        let node_blobs_ref = node_blobs.as_slice();
        let node_ref = node_descs.as_slice();
        let rel_ref = rel_blobs.as_slice();
        let wide_ref = wide_bytes.as_slice();

        let next_job = AtomicUsize::new(0);
        let arenas = par_try_collect_n(total_jobs, ctx_ref.workers, || {
            let mut arena = ChunkArena::new(local_tiles);
            let mut dec = FrameDecompressor::new()?;
            let mut local_rbuf = ReadRelBuf::new();
            let mut fnodes_tmp = Vec::with_capacity(64);
            let mut leaves = Vec::with_capacity(ctx_ref.max_dup);
            let mut places = Vec::with_capacity(ctx_ref.max_dup);
            let mut feat_parents = Vec::new();
            loop {
                let job = next_job.fetch_add(1, Ordering::Relaxed);
                if job >= total_jobs {
                    break;
                }
                if job < n_way {
                    let d = &way_ref[job];
                    let payload = &way_blobs_ref[d.blob_idx as usize][d.start..d.end];
                    let raw_frame =
                        dec.decode_owned(payload, d.raw_len as usize, d.comp_len != 0)?;
                    let frame_idx = arena.next_frame_idx()?;
                    decode_way_frame_zero_copy(
                        &raw_frame,
                        d.meta,
                        ctx_ref.way_base,
                        ctx_ref.node_rank,
                        &mut fnodes_tmp,
                        |fi, oid, fl, bnd, ts, te, cs, ce, fnodes| {
                            let (home_t, base_flags, home_tex) = ctx_ref.place_feature(
                                fi,
                                fl,
                                bnd,
                                &mut leaves,
                                &mut places,
                                &mut feat_parents,
                            );
                            arena.push_frame_feat(
                                frame_idx,
                                fi,
                                oid,
                                base_flags,
                                bnd,
                                home_t,
                                home_tex,
                                &places,
                                start_tile,
                                end_tile,
                                ts,
                                te,
                                cs,
                                ce,
                                fnodes,
                                &feat_parents,
                            )
                        },
                    )?;
                    arena.push_frame(raw_frame);
                } else if job < n_way + n_node {
                    let d = &node_ref[job - n_way];
                    let payload = &node_blobs_ref[d.blob_idx as usize][d.start..d.end];
                    let raw_frame =
                        dec.decode_owned(payload, d.raw_len as usize, d.comp_len != 0)?;
                    let frame_idx = arena.next_frame_idx()?;
                    decode_node_frame_zero_copy(&raw_frame, |fi, oid, fl, bnd, ts, te| {
                        let (home_t, base_flags, home_tex) = ctx_ref.place_feature(
                            fi,
                            fl,
                            bnd,
                            &mut leaves,
                            &mut places,
                            &mut feat_parents,
                        );
                        arena.push_frame_feat(
                            frame_idx,
                            fi,
                            oid,
                            base_flags,
                            bnd,
                            home_t,
                            home_tex,
                            &places,
                            start_tile,
                            end_tile,
                            ts,
                            te,
                            0,
                            0,
                            &[],
                            &feat_parents,
                        )
                    })?;
                    arena.push_frame(raw_frame);
                } else if job < n_way + n_node + n_rel {
                    let mut cur = rel_ref[job - n_way - n_node].as_slice();
                    while local_rbuf.read_next(&mut cur)? {
                        let (home_t, base_flags, home_tex) = ctx_ref.place_feature(
                            local_rbuf.feat_idx,
                            local_rbuf.flags,
                            local_rbuf.bounds,
                            &mut leaves,
                            &mut places,
                            &mut feat_parents,
                        );
                        arena.push_rel_buf(
                            &local_rbuf,
                            base_flags,
                            home_t,
                            home_tex,
                            &places,
                            start_tile,
                            end_tile,
                            &feat_parents,
                        )?;
                    }
                } else {
                    arena.push_bucket_bytes(wide_ref, start_tile)?;
                }
            }
            Ok(arena)
        })?;
        drop(way_blobs);
        drop(node_blobs);
        drop(rel_blobs);
        Ok(arenas)
    };

    type ArenaConsumer<'a> = &'a mut dyn FnMut(usize, usize, &[ChunkArena]) -> Result<()>;
    let process_prefetched_group =
        |prep: PrefetchedGroup, on_arenas: ArenaConsumer<'_>| -> Result<()> {
            match prep {
                PrefetchedGroup::Direct {
                    start_tile,
                    end_tile,
                    way_blobs,
                    way_descs,
                    node_blobs,
                    node_descs,
                    rel_blobs,
                    wide_bytes,
                } => {
                    let arenas = decode_direct_group_to_arenas(
                        start_tile, end_tile, way_blobs, way_descs, node_blobs, node_descs,
                        rel_blobs, wide_bytes,
                    )?;
                    on_arenas(start_tile, end_tile, &arenas)
                }
                PrefetchedGroup::Split {
                    sub_start,
                    sub_end,
                    g_way_names,
                    g_node_names,
                    g_rel_names,
                    mut g_wide_subs,
                } => {
                    let num_g_subs = sub_end - sub_start;
                    let local_waves = num_g_subs.div_ceil(MAX_WRITERS_PER_WAVE).max(1);
                    for lw in 0..local_waves {
                        let s_lo = sub_start + lw * MAX_WRITERS_PER_WAVE;
                        let s_hi = (s_lo + MAX_WRITERS_PER_WAVE).min(sub_end);
                        let is_last = lw + 1 == local_waves;
                        let sub_names = scatter_sbs_wave(
                            s_lo,
                            s_hi,
                            is_last,
                            "ext_sub",
                            &g_way_names,
                            &g_node_names,
                            &g_rel_names,
                            &tile_to_sub,
                            ctx_ref,
                        )?;
                        for (lb, sub_name_opt) in sub_names.into_iter().enumerate() {
                            let sub = s_lo + lb;
                            let (start_tile, end_tile) = sub_ranges[sub];
                            let mut arena = ChunkArena::new(end_tile - start_tile);
                            if let Some(sname) = sub_name_opt {
                                let bytes = budget.take_spill_bytes(&sname)?;
                                arena.push_bucket_bytes(&bytes, start_tile)?;
                            }
                            if let Some(wsub) = g_wide_subs[sub - sub_start].take() {
                                let wb = budget.take_spill_bytes(&wsub)?;
                                arena.push_bucket_bytes(&wb, start_tile)?;
                            }
                            on_arenas(start_tile, end_tile, &[arena])?;
                        }
                    }
                    Ok(())
                }
            }
        };

    if workers <= 1 {
        let mut reuse = Vec::new();
        let mut tile_scratch = InlineTileScratch::default();
        let mut mem_ranges = Vec::new();
        for g in &groups {
            let prep = prepare_group(
                g,
                &mut way_sb_names,
                &mut node_sb_names,
                &mut rel_sb_names,
                &mut wide_sub_names,
            )?;
            process_prefetched_group(prep, &mut |start_tile, end_tile, arenas| {
                for lt in 0..(end_tile - start_tile) {
                    let tile_idx = start_tile + lt;
                    let tip = store_writer.tip(tile_idx);
                    reuse = encode_tile_from_arenas(
                        arenas,
                        lt,
                        tip,
                        dictionary,
                        &exports,
                        options,
                        std::mem::take(&mut reuse),
                        &mut tile_scratch,
                        &mut mem_ranges,
                    )?;
                    store_writer.write_tile(tile_idx, &reuse)?;
                }
                Ok(())
            })?;
        }
    } else {
        struct CancelOnPanic<'a>(&'a AtomicBool, bool);
        impl Drop for CancelOnPanic<'_> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
        }

        let wave = budget.tile_wave_limit(options.target_tile_bytes, workers * 2);
        let write_chan_cap = wave.max(workers + 4);
        let max_recycle_cap = (options.target_tile_bytes as usize)
            .saturating_mul(4)
            .max(4 * 1024 * 1024);
        let cancelled = AtomicBool::new(false);
        let (rtx, rrx) = std::sync::mpsc::sync_channel::<Vec<u8>>(workers * 2);
        let rrx = Mutex::new(rrx);

        let tips_slice = &tips_ref;
        let groups_ref = &groups;
        let prepare_ref = &prepare_group;
        let exports_ref = &exports;

        std::thread::scope(|outer| -> Result<()> {
            let (write_tx, write_rx) =
                std::sync::mpsc::sync_channel::<(usize, Vec<u8>)>(write_chan_cap);
            let (pref_tx, pref_rx) = std::sync::mpsc::sync_channel::<Result<PrefetchedGroup>>(1);

            let sw_ref = &mut store_writer;
            let cancelled_w = &cancelled;
            let writer_handle = outer.spawn(move || -> Result<()> {
                let mut guard = CancelOnPanic(cancelled_w, true);
                let mut reorder: std::collections::BTreeMap<usize, Vec<u8>> =
                    std::collections::BTreeMap::new();
                let mut next_write = 0usize;
                while let Ok((tile_idx, encoded)) = write_rx.recv() {
                    if cancelled_w.load(Ordering::Relaxed) {
                        break;
                    }
                    reorder.insert(tile_idx, encoded);
                    while let Some(encoded) = reorder.remove(&next_write) {
                        sw_ref.write_tile(next_write, &encoded)?;
                        next_write += 1;
                        if encoded.capacity() <= max_recycle_cap {
                            let _ = rtx.try_send(encoded);
                        }
                    }
                }
                if cancelled_w.load(Ordering::Relaxed) {
                    guard.1 = false;
                    return Ok(());
                }
                ensure!(next_write == num_tiles, "missing encoded GOL tile");
                guard.1 = false;
                Ok(())
            });

            let way_sbs_ref = &mut way_sb_names;
            let node_sbs_ref = &mut node_sb_names;
            let rel_sbs_ref = &mut rel_sb_names;
            let wide_subs_ref = &mut wide_sub_names;
            let cancelled_p = &cancelled;
            let prefetch_handle = outer.spawn(move || {
                let mut guard = CancelOnPanic(cancelled_p, true);
                for g in groups_ref {
                    if cancelled_p.load(Ordering::Relaxed) {
                        break;
                    }
                    let res = prepare_ref(g, way_sbs_ref, node_sbs_ref, rel_sbs_ref, wide_subs_ref);
                    let failed = res.is_err();
                    if pref_tx.send(res).is_err() || failed {
                        break;
                    }
                }
                guard.1 = false;
            });

            let encode_arenas_parallel =
                |start_tile: usize, end_tile: usize, arenas: &[ChunkArena]| -> Result<()> {
                    let local_tiles = end_tile - start_tile;
                    if local_tiles == 0 {
                        return Ok(());
                    }
                    let dispatch_order: Vec<usize> = if local_tiles == 1 {
                        vec![0]
                    } else {
                        let mut counts: Vec<(usize, usize)> = (0..local_tiles)
                            .map(|lt| {
                                let c: usize = arenas.iter().map(|a| a.by_tile[lt].len()).sum();
                                (lt, c)
                            })
                            .collect();
                        let heavy_k = (workers * 2).min(local_tiles);
                        counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                        let mut is_heavy = vec![false; local_tiles];
                        let mut order = Vec::with_capacity(local_tiles);
                        for &(lt, _) in &counts[..heavy_k] {
                            is_heavy[lt] = true;
                            order.push(lt);
                        }
                        for (lt, &h) in is_heavy.iter().enumerate() {
                            if !h {
                                order.push(lt);
                            }
                        }
                        order
                    };
                    let order_slice = dispatch_order.as_slice();
                    let next_pos = AtomicUsize::new(0);
                    par_try_run_n(local_tiles, workers, || {
                        let mut tile_scratch = InlineTileScratch::default();
                        let mut mem_ranges = Vec::new();
                        loop {
                            if cancelled.load(Ordering::Relaxed) {
                                break;
                            }
                            let pos = next_pos.fetch_add(1, Ordering::Relaxed);
                            if pos >= local_tiles {
                                break;
                            }
                            let lt = order_slice[pos];
                            let tile_idx = start_tile + lt;
                            let buf = rrx
                                .lock()
                                .ok()
                                .and_then(|r| r.try_recv().ok())
                                .unwrap_or_default();
                            let enc = match encode_tile_from_arenas(
                                arenas,
                                lt,
                                tips_slice[tile_idx],
                                dictionary,
                                exports_ref,
                                options,
                                buf,
                                &mut tile_scratch,
                                &mut mem_ranges,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    cancelled.store(true, Ordering::Relaxed);
                                    return Err(e);
                                }
                            };
                            if write_tx.send((tile_idx, enc)).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Ok(())
                    })
                };

            let enc_res: Result<()> = (|| {
                while let Ok(prep_res) = pref_rx.recv() {
                    if cancelled.load(Ordering::Relaxed) {
                        break;
                    }
                    process_prefetched_group(prep_res?, &mut |st, et, arenas| {
                        encode_arenas_parallel(st, et, arenas)
                    })?;
                }
                Ok(())
            })();
            if enc_res.is_err() {
                cancelled.store(true, Ordering::Relaxed);
            }
            drop(pref_rx);
            drop(write_tx);
            let pref_join = prefetch_handle
                .join()
                .map_err(|_| anyhow::anyhow!("Stage 6d prefetcher panicked"));
            let writer_res = writer_handle
                .join()
                .map_err(|_| anyhow::anyhow!("GOL writer thread panicked"))?;
            writer_res?;
            pref_join?;
            enc_res?;
            Ok(())
        })?;
    }

    // Defensive cleanup of any unclaimed empty spatial/wide spill files.
    for name in node_sb_names
        .into_iter()
        .chain(way_sb_names)
        .chain(rel_sb_names)
        .chain(wide_sub_names)
        .flatten()
    {
        budget.remove_file(&name);
    }

    store_writer.finish()
}
