//! Stage 4: Way-Node Join -> Morton Spatial Way Buckets (`ext_way_sb_*.spill` & `ext_way_meta_*.spill`).
//!
//! Two engines:
//!   1. In-RAM / Small-Disk Sort-Batch-Merge (`!use_single_sweep`): single PBF decode per way block.
//!   2. Single-Sweep External Join (`use_single_sweep` with `NodeIdRank`):
//!      Phase 4.1 (`ext_wreq_s*.spill`, optionally fused into Stage 1) ->
//!      Phase 4.2 (1 double-buffered sequential sweep of `nodes_compact` -> `ext_wres_b*.spill`) ->
//!      Phase 4.3 (per-batch streaming scatter into `resolved_xy` + parallel way assembly).
use super::{
    codec::{
        FrameCompressor, FrameDecompressor, FrameDesc, FrameStreamReader, META_FRAME_TARGET_BYTES,
        SpatialPartition, StagedWayRec, WAY_FRAME_TARGET_BYTES, WAY_META_SHARDS,
        decode_way_frame_owned, encode_compact_way_rec, encode_way_meta_rec, pack_xy,
        read_exact_hdr_or_eof, read_staged_way, read_svarint_slice, read_uvarint_slice, unpack_xy,
        write_frame_raw, write_staged_way,
    },
    parallel::{
        build_chunk_spans, par_decode_pbf_blocks, par_radix_sort_by_u64, par_sort_by_key,
        par_try_map_chunks,
    },
    progress,
};
use crate::build::{
    TileZooms,
    compact_nodes::{AtomicBitSet, CHUNK_NODES, CompactNodeStore, NodeIdRankCursor, WayReq},
    dictionary::Dictionary,
    directory::cell,
    pbf::{self, BLOCK_HAS_WAYS, ExtRawWay, PbfBlockLoc},
    signed,
    spill::{MemoryBudget, SpillWriter, sequential_reader},
    strings::FxHashMap,
    tags::count_encoded_tags,
    varint,
};
use anyhow::{Result, ensure};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

const VERT_FOUND_BIT: u64 = 1u64 << 63;
const VERT_FEATURE_BIT: u64 = 1u64 << 62;
const VERT_NIDX_MASK: u64 = (1u64 << 62) - 1;
const CHUNK_SHIFT: u32 = CHUNK_NODES.trailing_zeros();

/// Apply the exact degenerate-way and closed-area closing-vertex filter.
/// Shared by Phase 4.1, Phase 4.3, and the in-RAM path so slot numbering is bit-for-bit identical.
#[inline]
pub(super) fn filter_way_refs(refs: &[i64], is_area_if_closed: bool) -> Option<(usize, bool)> {
    if refs.len() < 4 && refs.first() == refs.last() {
        return None;
    }
    let is_area = refs.len() >= 4 && refs.first() == refs.last() && is_area_if_closed;
    let len = if is_area { refs.len() - 1 } else { refs.len() };
    if len < 2 {
        return None;
    }
    Some((len, is_area))
}

#[inline]
fn count_part_slots(ways: &[ExtRawWay], refs: &[i64]) -> (usize, u64) {
    let mut slots = 0usize;
    let mut omitted_deg = 0u64;
    for w in ways {
        let r = &refs[w.ref_start..w.ref_start + w.ref_len as usize];
        if let Some((len, _)) = filter_way_refs(r, w.is_area_if_closed) {
            slots += len;
        } else {
            omitted_deg += 1;
        }
    }
    (slots, omitted_deg)
}

/// Packed 12-byte shard-local request used by Single-Sweep External Stage 4 Join.
#[derive(Clone, Copy)]
struct ShardNidxReq {
    local_nidx: u32,
    slot: u32,
    batch_id: u32,
}

pub(super) struct SingleSweepBatch {
    pub(super) wb_start: usize,
    pub(super) wb_end: usize,
    pub(super) total_slots: usize,
    pub(super) resolved_count: usize,
    pub(super) omitted_degenerate: u64,
}

pub(super) struct FusedStage41 {
    pub(super) batches: Vec<SingleSweepBatch>,
    pub(super) wreq_names: Vec<Option<String>>,
    pub(super) wreq_counts: Vec<usize>,
    pub(super) total_scattered_verts: usize,
}

type WreqChunkFrames = (Vec<(usize, u32, u32, bool, Vec<u8>)>, usize);
type DecodedWayPart = (Vec<ExtRawWay>, Vec<i64>, Vec<u8>);

struct WayPart {
    ways: Vec<ExtRawWay>,
    refs: Vec<i64>,
    tags: Vec<u8>,
    slot_start: usize,
}

/// Stateful Phase 4.1 scatterer mapping way-vertex node IDs into shard-local `ext_wreq_s*.spill`
/// files, shared by fused Stage 1 (`run_fused_stage1`) and standalone Stage 4 (`run_stage4`).
pub(super) struct Phase41Scatterer<'a> {
    budget: &'a MemoryBudget,
    workers: usize,
    shard_starts: Vec<u64>,
    max_ss_verts: usize,
    wreq_wbuf_cap: usize,
    batches: Vec<SingleSweepBatch>,
    wreq_counts: Vec<usize>,
    wreq_names: Vec<Option<String>>,
    wreq_writers: Vec<Option<BufWriter<File>>>,
    wb_idx: usize,
    cur_wb_start: usize,
    cur_total_slots: usize,
    cur_resolved_count: usize,
    cur_omitted_deg: u64,
    total_scattered_verts: usize,
    pending: Vec<(Vec<ExtRawWay>, Vec<i64>, usize)>,
}

impl<'a> Phase41Scatterer<'a> {
    pub(super) fn new(
        node_store: &CompactNodeStore,
        budget: &'a MemoryBudget,
        workers: usize,
    ) -> Self {
        let num_shards = node_store.num_shards();
        let batch_ram =
            (budget.limit_bytes() * 3 / 10).clamp(8 * 1024 * 1024, 6 * 1024 * 1024 * 1024);
        Self {
            budget,
            workers,
            shard_starts: (0..num_shards)
                .map(|s| node_store.shard_start_nidx(s))
                .collect(),
            max_ss_verts: ((batch_ram / 8) as usize).clamp(65_536, 750_000_000),
            wreq_wbuf_cap: (8 * 1024 * 1024 / num_shards.max(1)).clamp(16 * 1024, 128 * 1024),
            batches: Vec::new(),
            wreq_counts: vec![0; num_shards],
            wreq_names: vec![None; num_shards],
            wreq_writers: (0..num_shards).map(|_| None).collect(),
            wb_idx: 0,
            cur_wb_start: 0,
            cur_total_slots: 0,
            cur_resolved_count: 0,
            cur_omitted_deg: 0,
            total_scattered_verts: 0,
            pending: Vec::new(),
        }
    }

    fn scatter_slices(
        &mut self,
        parts: &[(&[ExtRawWay], &[i64], usize)],
        node_store: &CompactNodeStore,
    ) -> Result<()> {
        if parts.is_empty() {
            return Ok(());
        }
        let batch_id = self.batches.len() as u32;
        let shard_starts = self.shard_starts.as_slice();
        let num_shards = shard_starts.len();
        let grouped: Vec<WreqChunkFrames> = par_try_map_chunks(parts, 1, self.workers, |chunk| {
            let mut sbufs: Vec<Vec<u8>> = (0..num_shards).map(|_| Vec::new()).collect();
            let mut scnts: Vec<u32> = vec![0; num_shards];
            let mut prev_slot: Vec<usize> = vec![0; num_shards];
            let mut prev_local_nidx: Vec<i64> = vec![0; num_shards];
            let mut rank_cursor = NodeIdRankCursor::new();
            let mut chunk_res = 0usize;
            for &(pw, pr, slot0) in chunk {
                let mut slot = slot0;
                for w in pw {
                    let refs = &pr[w.ref_start..w.ref_start + w.ref_len as usize];
                    let Some((len, _)) = filter_way_refs(refs, w.is_area_if_closed) else {
                        continue;
                    };
                    for &nid in &refs[..len] {
                        if let Some(nidx) = node_store.lookup_nidx_cached(nid, &mut rank_cursor) {
                            let s = node_store.shard_of_nidx(nidx);
                            let local_nidx = (nidx - shard_starts[s]) as i64;
                            let nidx_delta = local_nidx - prev_local_nidx[s];
                            prev_local_nidx[s] = local_nidx;
                            debug_assert!(slot >= prev_slot[s]);
                            let delta = slot - prev_slot[s];
                            prev_slot[s] = slot;
                            let b = &mut sbufs[s];
                            signed(b, nidx_delta);
                            varint(b, delta as u64);
                            scnts[s] += 1;
                            chunk_res += 1;
                        }
                        slot += 1;
                    }
                }
            }
            let mut comp = FrameCompressor::new()?;
            let mut comp_buf = Vec::new();
            let mut out = Vec::new();
            for s in 0..num_shards {
                if scnts[s] == 0 {
                    continue;
                }
                let (raw_len, compressed, payload) =
                    comp.compress_frame(&mut sbufs[s], &mut comp_buf)?;
                out.push((s, scnts[s], raw_len, compressed, payload));
            }
            Ok((out, chunk_res))
        })?;
        for (frames, chunk_res) in grouped {
            self.cur_resolved_count += chunk_res;
            for (s, cnt, raw_len, is_comp, payload) in frames {
                if self.wreq_writers[s].is_none() {
                    let name = format!("ext_wreq_s{s}.spill");
                    let f = self.budget.create_file(&name)?;
                    self.wreq_names[s] = Some(name);
                    self.wreq_writers[s] = Some(BufWriter::with_capacity(self.wreq_wbuf_cap, f));
                }
                let w = self.wreq_writers[s].as_mut().unwrap();
                let comp_len = if is_comp { payload.len() as u32 } else { 0u32 };
                let mut hdr = [0u8; 16];
                hdr[0..4].copy_from_slice(&batch_id.to_le_bytes());
                hdr[4..8].copy_from_slice(&cnt.to_le_bytes());
                hdr[8..12].copy_from_slice(&raw_len.to_le_bytes());
                hdr[12..16].copy_from_slice(&comp_len.to_le_bytes());
                w.write_all(&hdr)?;
                w.write_all(&payload)?;
                self.wreq_counts[s] += cnt as usize;
            }
        }
        Ok(())
    }

    fn flush_pending(&mut self, node_store: &CompactNodeStore) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let slices: Vec<(&[ExtRawWay], &[i64], usize)> = pending
            .iter()
            .map(|(pw, pr, s0)| (pw.as_slice(), pr.as_slice(), *s0))
            .collect();
        self.scatter_slices(&slices, node_store)
    }

    fn close_batch_if_nonempty(&mut self) {
        if self.cur_wb_start < self.wb_idx {
            self.total_scattered_verts += self.cur_resolved_count;
            self.batches.push(SingleSweepBatch {
                wb_start: self.cur_wb_start,
                wb_end: self.wb_idx,
                total_slots: self.cur_total_slots,
                resolved_count: self.cur_resolved_count,
                omitted_degenerate: self.cur_omitted_deg,
            });
            self.cur_wb_start = self.wb_idx;
            self.cur_total_slots = 0;
            self.cur_resolved_count = 0;
            self.cur_omitted_deg = 0;
        }
    }

    pub(super) fn push_block(
        &mut self,
        ways: Vec<ExtRawWay>,
        way_refs: Vec<i64>,
        node_store: &CompactNodeStore,
    ) -> Result<()> {
        let (blk_slots, blk_deg) = count_part_slots(&ways, &way_refs);
        self.cur_omitted_deg += blk_deg;
        let part_slot_start = self.cur_total_slots;
        self.cur_total_slots += blk_slots;
        self.pending.push((ways, way_refs, part_slot_start));
        self.wb_idx += 1;
        if self.pending.len() >= 32 || self.cur_total_slots >= self.max_ss_verts {
            self.flush_pending(node_store)?;
            if self.cur_total_slots >= self.max_ss_verts {
                self.close_batch_if_nonempty();
            }
        }
        Ok(())
    }

    fn scatter_wave(
        &mut self,
        parts: &[DecodedWayPart],
        wb_count: usize,
        node_store: &CompactNodeStore,
    ) -> Result<()> {
        let mut slices: Vec<(&[ExtRawWay], &[i64], usize)> = Vec::with_capacity(parts.len());
        for (pw, pr, _) in parts {
            slices.push((pw.as_slice(), pr.as_slice(), self.cur_total_slots));
            let (slots, deg) = count_part_slots(pw, pr);
            self.cur_total_slots += slots;
            self.cur_omitted_deg += deg;
        }
        self.wb_idx += wb_count;
        self.scatter_slices(&slices, node_store)?;
        if self.cur_total_slots >= self.max_ss_verts {
            self.close_batch_if_nonempty();
        }
        Ok(())
    }

    pub(super) fn finish(mut self, node_store: &CompactNodeStore) -> Result<FusedStage41> {
        let res: Result<()> = (|| {
            self.flush_pending(node_store)?;
            self.close_batch_if_nonempty();
            for w in self.wreq_writers.drain(..).flatten() {
                let _ = w.into_inner().map_err(|e| e.into_error())?;
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.discard();
            return Err(e);
        }
        Ok(FusedStage41 {
            batches: self.batches,
            wreq_names: self.wreq_names,
            wreq_counts: self.wreq_counts,
            total_scattered_verts: self.total_scattered_verts,
        })
    }

    pub(super) fn discard(mut self) {
        self.wreq_writers.clear();
        for name in self.wreq_names.drain(..).flatten() {
            self.budget.remove_file(&name);
        }
    }
}

fn prepare_resolved_buffers(
    resolved_xy: &mut Vec<AtomicU64>,
    resolved_meta: &mut Vec<AtomicU64>,
    total_slots: usize,
    workers: usize,
) {
    let prev_len = resolved_meta.len();
    if prev_len < total_slots {
        resolved_xy.resize_with(total_slots, || AtomicU64::new(0));
        resolved_meta.resize_with(total_slots, || AtomicU64::new(0));
    }
    let clear_len = prev_len.min(total_slots);
    if clear_len > 0 {
        if workers <= 1 || clear_len < 65_536 {
            for m in &resolved_meta[..clear_len] {
                m.store(0, Ordering::Relaxed);
            }
        } else {
            let per = clear_len.div_ceil(workers).max(16_384);
            let meta_slice = &resolved_meta[..clear_len];
            std::thread::scope(|scope| {
                for ch in meta_slice.chunks(per) {
                    scope.spawn(move || {
                        for m in ch {
                            m.store(0, Ordering::Relaxed);
                        }
                    });
                }
            });
        }
    }
}

fn resolve_way_batch_nodes(
    nodes: &CompactNodeStore,
    reqs: &[WayReq],
    is_feature_bits: &AtomicBitSet,
    resolved_xy: &[AtomicU64],
    resolved_meta: &[AtomicU64],
    workers: usize,
) -> Result<()> {
    let spans = build_chunk_spans(reqs, &nodes.chunk_first_ids, |r| r.nid());
    if spans.is_empty() {
        return Ok(());
    }
    let _ = par_try_map_chunks(&spans, 3, workers, |group| {
        let mut raw_buf = Vec::with_capacity(CHUNK_NODES * 10);
        for &(ci, rstart, rend) in group {
            nodes.resolve_chunk_way_reqs(
                ci,
                &reqs[rstart..rend],
                &mut raw_buf,
                |slot, nidx, n| {
                    let feat_bit = if is_feature_bits.get(nidx) {
                        VERT_FEATURE_BIT
                    } else {
                        0
                    };
                    let s = slot as usize;
                    resolved_xy[s].store(pack_xy(n.x, n.y), Ordering::Relaxed);
                    resolved_meta[s].store(VERT_FOUND_BIT | feat_bit | nidx, Ordering::Relaxed);
                    Ok(())
                },
            )?;
        }
        Ok(())
    })?;
    Ok(())
}

struct AssembledWayChunk {
    frames: Vec<(u16, u32, bool, Vec<u8>)>, // (sb, raw_len, is_comp, payload)
    meta_frames: Vec<(u32, bool, Vec<u8>)>, // (raw_len, is_comp, payload)
    first_id: i64,
    last_id: i64,
    count: u32,
    sorted: bool,
    dup_id: Option<i64>,
    omitted: u64,
    leaf_weights: FxHashMap<u32, u64>,
    rel_ways: Vec<(i64, u32, [i32; 4])>,
}

enum WayNodeLookup<'a> {
    Meta(&'a [AtomicU64]),
    IdRank {
        nodes: &'a CompactNodeStore,
        is_feature_bits: &'a AtomicBitSet,
    },
}

/// Zero-copy parallel way assembly directly over `WayPart`s, shared by both
/// Engine 1 (`WayNodeLookup::Meta`) and Engine 2 (`WayNodeLookup::IdRank`).
#[allow(clippy::too_many_arguments)]
fn assemble_way_parts_parallel(
    parts: &[WayPart],
    resolved_xy: &[AtomicU64],
    node_lookup: WayNodeLookup<'_>,
    used_by_way_bits: &AtomicBitSet,
    way_link_bits: &AtomicBitSet,
    wanted_slice: &[i64],
    sp: &SpatialPartition,
    workers: usize,
) -> Result<Vec<AssembledWayChunk>> {
    let total_sb = sp.total_buckets();
    let lookup_ref = &node_lookup;
    par_try_map_chunks(parts, 1, workers, |pchunk| {
        let mut frames: Vec<(u16, u32, bool, Vec<u8>)> = Vec::new();
        let mut meta_frames: Vec<(u32, bool, Vec<u8>)> = Vec::new();
        let mut meta_raw: Vec<u8> = Vec::new();
        let mut meta_prev_local = 0u32;
        let mut meta_px = 0i32;
        let mut meta_py = 0i32;
        let mut sb_raw: Vec<Vec<u8>> = (0..total_sb).map(|_| Vec::new()).collect();
        let mut sb_prev_local: Vec<u32> = vec![0; total_sb];
        let mut sb_prev_id: Vec<i64> = vec![0; total_sb];
        let mut comp_buf = Vec::new();
        let mut comp = FrameCompressor::new()?;

        let mut first_id = 0i64;
        let mut last_id = i64::MIN;
        let mut count = 0u32;
        let mut sorted = true;
        let mut dup_id = None;
        let mut omitted = 0u64;
        let mut leaf_weights: FxHashMap<u32, u64> = FxHashMap::default();
        let mut rel_ways: Vec<(i64, u32, [i32; 4])> = Vec::new();
        let mut wanted_cur = 0usize;

        let mut coords = Vec::with_capacity(1024);
        let mut fnodes_nidx = Vec::with_capacity(64);
        let mut way_nidxs = Vec::with_capacity(128);
        let mut rank_cursor = NodeIdRankCursor::new();

        for part in pchunk {
            let mut slot = part.slot_start;
            for w in &part.ways {
                let raw_refs = &part.refs[w.ref_start..w.ref_start + w.ref_len as usize];
                let Some((len, is_area)) = filter_way_refs(raw_refs, w.is_area_if_closed) else {
                    omitted += 1;
                    continue;
                };
                let start = slot;
                slot += len;
                let refs = &raw_refs[..len];
                let (mut x1, mut y1, mut x2, mut y2) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                let mut complete = true;
                match lookup_ref {
                    WayNodeLookup::Meta(resolved_meta) => {
                        for k in start..start + len {
                            let meta = resolved_meta[k].load(Ordering::Relaxed);
                            if (meta & VERT_FOUND_BIT) == 0 {
                                complete = false;
                                break;
                            }
                            let (x, y) = unpack_xy(resolved_xy[k].load(Ordering::Relaxed));
                            x1 = x1.min(x);
                            y1 = y1.min(y);
                            x2 = x2.max(x);
                            y2 = y2.max(y);
                        }
                    }
                    WayNodeLookup::IdRank { nodes, .. } => {
                        way_nidxs.clear();
                        for (off, &nid) in refs.iter().enumerate() {
                            let Some(nidx) = nodes.lookup_nidx_cached(nid, &mut rank_cursor) else {
                                complete = false;
                                break;
                            };
                            way_nidxs.push(nidx);
                            let (x, y) =
                                unpack_xy(resolved_xy[start + off].load(Ordering::Relaxed));
                            x1 = x1.min(x);
                            y1 = y1.min(y);
                            x2 = x2.max(x);
                            y2 = y2.max(y);
                        }
                    }
                }
                if !complete {
                    omitted += 1;
                    continue;
                }
                let mut flags = 8u16 | if is_area { 2 } else { 0 };
                fnodes_nidx.clear();
                coords.clear();
                varint(&mut coords, len as u64);
                let (mut px, mut py) = (x1, y1);
                match lookup_ref {
                    WayNodeLookup::Meta(resolved_meta) => {
                        for k in start..start + len {
                            let meta = resolved_meta[k].load(Ordering::Relaxed);
                            let nidx = meta & VERT_NIDX_MASK;
                            used_by_way_bits.set(nidx);
                            if (meta & VERT_FEATURE_BIT) != 0 {
                                way_link_bits.set(nidx);
                                fnodes_nidx.push(nidx);
                            }
                            let (x, y) = unpack_xy(resolved_xy[k].load(Ordering::Relaxed));
                            signed(&mut coords, i64::from(x) - i64::from(px));
                            signed(&mut coords, i64::from(y) - i64::from(py));
                            (px, py) = (x, y);
                        }
                    }
                    WayNodeLookup::IdRank {
                        is_feature_bits, ..
                    } => {
                        for (off, &nidx) in way_nidxs.iter().enumerate() {
                            used_by_way_bits.set(nidx);
                            if is_feature_bits.get(nidx) {
                                way_link_bits.set(nidx);
                                fnodes_nidx.push(nidx);
                            }
                            let (x, y) =
                                unpack_xy(resolved_xy[start + off].load(Ordering::Relaxed));
                            signed(&mut coords, i64::from(x) - i64::from(px));
                            signed(&mut coords, i64::from(y) - i64::from(py));
                            (px, py) = (x, y);
                        }
                    }
                }
                if !fnodes_nidx.is_empty() {
                    flags |= 32;
                }
                let mut prev = 0i64;
                for &nid in refs {
                    signed(&mut coords, nid - prev);
                    prev = nid;
                }
                let tags = &part.tags[w.tag_start..w.tag_start + w.tag_len as usize];
                let bounds = [x1, y1, x2, y2];

                if count == 0 {
                    first_id = w.id;
                    wanted_cur = wanted_slice.partition_point(|&id| id < w.id);
                } else {
                    if w.id == last_id {
                        dup_id = Some(w.id);
                    }
                    if w.id < last_id {
                        sorted = false;
                    }
                }
                last_id = w.id;

                if sorted {
                    while wanted_cur < wanted_slice.len() && wanted_slice[wanted_cur] < w.id {
                        wanted_cur += 1;
                    }
                    if wanted_cur < wanted_slice.len() && wanted_slice[wanted_cur] == w.id {
                        rel_ways.push((w.id, count, bounds));
                        wanted_cur += 1;
                    }
                }
                let c = cell(bounds);
                let tag_count = u64::from(count_encoded_tags(tags));
                let body = coords.len() as u64 + (fnodes_nidx.len() as u64) * 8;
                *leaf_weights.entry(c).or_insert(0) += 64 + tag_count * 16 + body;

                let sb = sp.bucket_of_cell(c);
                encode_compact_way_rec(
                    &mut sb_raw[sb],
                    &mut sb_prev_local[sb],
                    count,
                    &mut sb_prev_id[sb],
                    w.id,
                    flags,
                    bounds,
                    tags,
                    &coords,
                    &fnodes_nidx,
                );
                let way_est = 40u64
                    + tags.len() as u64
                    + coords.len() as u64
                    + (fnodes_nidx.len() as u64) * 4;
                encode_way_meta_rec(
                    &mut meta_raw,
                    &mut meta_prev_local,
                    count,
                    &mut meta_px,
                    &mut meta_py,
                    bounds,
                    way_est,
                    &fnodes_nidx,
                );
                count += 1;

                if meta_raw.len() >= META_FRAME_TARGET_BYTES {
                    let (rlen, compressed, payload) =
                        comp.compress_frame(&mut meta_raw, &mut comp_buf)?;
                    meta_frames.push((rlen, compressed, payload));
                    meta_prev_local = 0;
                    meta_px = 0;
                    meta_py = 0;
                }

                if sb_raw[sb].len() >= WAY_FRAME_TARGET_BYTES {
                    let (rlen, compressed, payload) =
                        comp.compress_frame(&mut sb_raw[sb], &mut comp_buf)?;
                    frames.push((sb as u16, rlen, compressed, payload));
                    sb_prev_local[sb] = 0;
                    sb_prev_id[sb] = 0;
                }
            }
        }
        for (sb, raw) in sb_raw.iter_mut().enumerate() {
            if !raw.is_empty() {
                let (rlen, compressed, payload) = comp.compress_frame(raw, &mut comp_buf)?;
                frames.push((sb as u16, rlen, compressed, payload));
            }
        }
        if !meta_raw.is_empty() {
            let (rlen, compressed, payload) = comp.compress_frame(&mut meta_raw, &mut comp_buf)?;
            meta_frames.push((rlen, compressed, payload));
        }
        Ok(AssembledWayChunk {
            frames,
            meta_frames,
            first_id,
            last_id,
            count,
            sorted,
            dup_id,
            omitted,
            leaf_weights,
            rel_ways,
        })
    })
}

type SortedWayBuckets = (Vec<Option<String>>, Vec<Option<String>>);

/// External k-way merge sort of spatial way buckets by `way.id` (only invoked if
/// an input PBF has out-of-order ways), re-writing them into Morton spatial buckets
/// with exact sorted relative way indices (`0..num_ways`).
#[allow(clippy::too_many_arguments)]
fn sort_staged_ways_spatial<'b>(
    way_sb_names: Vec<Option<String>>,
    sp: &SpatialPartition,
    wanted_way_ids: &[i64],
    leaf_weights_out: &mut FxHashMap<u32, u64>,
    rel_way_lookup_out: &mut Vec<(i64, u32, [i32; 4])>,
    budget: &'b MemoryBudget,
    workers: usize,
) -> Result<SortedWayBuckets> {
    let run_budget = budget.sort_buffer_bytes().max(2 * 1024 * 1024);
    let mut run_buf: Vec<StagedWayRec> = Vec::new();
    let mut run_bytes = 0usize;
    let mut run_names: Vec<String> = Vec::new();
    let mut run_files: Vec<File> = Vec::new();

    let flush_run = |buf: &mut Vec<StagedWayRec>,
                     run_names: &mut Vec<String>,
                     run_files: &mut Vec<File>|
     -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        par_sort_by_key(buf, |w| w.id, workers);
        let name = format!("ext_way_run_{}.spill", run_files.len());
        let mut bw = BufWriter::with_capacity(256 * 1024, budget.create_file(&name)?);
        for rec in buf.iter() {
            write_staged_way(&mut bw, rec)?;
        }
        let f = bw.into_inner().map_err(|e| e.into_error())?;
        run_names.push(name);
        run_files.push(f);
        buf.clear();
        Ok(())
    };

    for name in way_sb_names.into_iter().flatten() {
        let mut rdr = FrameStreamReader::new(budget.open_spill_read(&name)?)?;
        while let Some((_, frame)) = rdr.next_frame()? {
            decode_way_frame_owned(frame, |rec| {
                run_bytes += 96 + rec.tags.len() + rec.coords.len() + rec.fnodes_nidx.len() * 8;
                run_buf.push(rec);
                if run_bytes >= run_budget {
                    flush_run(&mut run_buf, &mut run_names, &mut run_files)?;
                    run_bytes = 0;
                }
                Ok(())
            })?;
        }
        drop(rdr);
        budget.remove_file(&name);
    }
    flush_run(&mut run_buf, &mut run_names, &mut run_files)?;

    let total_sb = sp.total_buckets();
    let mut out_names: Vec<Option<String>> = vec![None; total_sb];
    let mut out_writers: Vec<Option<SpillWriter<'b>>> = (0..total_sb).map(|_| None).collect();
    let mut meta_out_names: Vec<Option<String>> = vec![None; WAY_META_SHARDS];
    let mut meta_out_writers: Vec<Option<SpillWriter<'b>>> =
        (0..WAY_META_SHARDS).map(|_| None).collect();
    let mut meta_raw: Vec<u8> = Vec::new();
    let mut meta_prev_local = 0u32;
    let mut meta_px = 0i32;
    let mut meta_py = 0i32;
    let mut meta_rr = 0usize;
    let mut sb_raw: Vec<Vec<u8>> = (0..total_sb).map(|_| Vec::new()).collect();
    let mut sb_prev_local: Vec<u32> = vec![0; total_sb];
    let mut sb_prev_id: Vec<i64> = vec![0; total_sb];
    let mut comp_buf = Vec::new();
    let mut comp = FrameCompressor::new()?;

    let mut readers: Vec<BufReader<File>> = run_files
        .into_iter()
        .map(sequential_reader)
        .collect::<Result<_>>()?;
    let mut heads: Vec<Option<StagedWayRec>> = (0..readers.len()).map(|_| None).collect();
    let mut heap: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::with_capacity(readers.len());
    for (ri, r) in readers.iter_mut().enumerate() {
        if let Some(rec) = read_staged_way(r)? {
            heap.push(Reverse((rec.id, ri)));
            heads[ri] = Some(rec);
        }
    }

    let mut prev_id = None;
    let mut rel_wfi = 0u32;
    let mut wanted_cursor = 0usize;
    leaf_weights_out.clear();
    rel_way_lookup_out.clear();

    let flush_sb = |sb: usize,
                    out_names: &mut [Option<String>],
                    out_writers: &mut [Option<SpillWriter<'b>>],
                    raw: &mut Vec<u8>,
                    comp_buf: &mut Vec<u8>,
                    comp: &mut FrameCompressor,
                    prev_local: &mut u32,
                    prev_id: &mut i64|
     -> Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        if out_writers[sb].is_none() {
            let name = format!("ext_way_sb_sorted_{sb}.spill");
            let w = budget.create_spill_writer(&name, 64 * 1024)?;
            out_names[sb] = Some(name);
            out_writers[sb] = Some(w);
        }
        let (rlen, compressed, payload) = comp.compress_frame_borrowed(raw, comp_buf)?;
        write_frame_raw(
            out_writers[sb].as_mut().unwrap(),
            rlen,
            compressed,
            0,
            payload,
        )?;
        raw.clear();
        *prev_local = 0;
        *prev_id = 0;
        Ok(())
    };

    let flush_meta = |meta_rr: &mut usize,
                      meta_out_names: &mut [Option<String>],
                      meta_out_writers: &mut [Option<SpillWriter<'b>>],
                      meta_raw: &mut Vec<u8>,
                      comp_buf: &mut Vec<u8>,
                      comp: &mut FrameCompressor,
                      prev_local: &mut u32,
                      px: &mut i32,
                      py: &mut i32|
     -> Result<()> {
        if meta_raw.is_empty() {
            return Ok(());
        }
        let ms = *meta_rr % WAY_META_SHARDS;
        *meta_rr += 1;
        if meta_out_writers[ms].is_none() {
            let name = format!("ext_way_meta_sorted_{ms}.spill");
            let w = budget.create_spill_writer(&name, 64 * 1024)?;
            meta_out_names[ms] = Some(name);
            meta_out_writers[ms] = Some(w);
        }
        let (rlen, compressed, payload) = comp.compress_frame_borrowed(meta_raw, comp_buf)?;
        write_frame_raw(
            meta_out_writers[ms].as_mut().unwrap(),
            rlen,
            compressed,
            0,
            payload,
        )?;
        meta_raw.clear();
        *prev_local = 0;
        *px = 0;
        *py = 0;
        Ok(())
    };

    while let Some(Reverse((_, ri))) = heap.pop() {
        let rec = heads[ri].take().unwrap();
        if let Some(prev) = prev_id {
            ensure!(rec.id != prev, "duplicate OSM way ID {}", rec.id);
        }
        prev_id = Some(rec.id);
        while wanted_cursor < wanted_way_ids.len() && wanted_way_ids[wanted_cursor] < rec.id {
            wanted_cursor += 1;
        }
        if wanted_cursor < wanted_way_ids.len() && wanted_way_ids[wanted_cursor] == rec.id {
            rel_way_lookup_out.push((rec.id, rel_wfi, rec.bounds));
            wanted_cursor += 1;
        }
        let c = cell(rec.bounds);
        let tag_count = u64::from(count_encoded_tags(&rec.tags));
        let body = rec.coords.len() as u64 + (rec.fnodes_nidx.len() as u64) * 8;
        *leaf_weights_out.entry(c).or_insert(0) += 64 + tag_count * 16 + body;

        let sb = sp.bucket_of_cell(c);
        encode_compact_way_rec(
            &mut sb_raw[sb],
            &mut sb_prev_local[sb],
            rel_wfi,
            &mut sb_prev_id[sb],
            rec.id,
            rec.flags,
            rec.bounds,
            &rec.tags,
            &rec.coords,
            &rec.fnodes_nidx,
        );
        let way_est = 40u64
            + rec.tags.len() as u64
            + rec.coords.len() as u64
            + (rec.fnodes_nidx.len() as u64) * 4;
        encode_way_meta_rec(
            &mut meta_raw,
            &mut meta_prev_local,
            rel_wfi,
            &mut meta_px,
            &mut meta_py,
            rec.bounds,
            way_est,
            &rec.fnodes_nidx,
        );
        rel_wfi += 1;
        if meta_raw.len() >= META_FRAME_TARGET_BYTES {
            flush_meta(
                &mut meta_rr,
                &mut meta_out_names,
                &mut meta_out_writers,
                &mut meta_raw,
                &mut comp_buf,
                &mut comp,
                &mut meta_prev_local,
                &mut meta_px,
                &mut meta_py,
            )?;
        }
        if sb_raw[sb].len() >= WAY_FRAME_TARGET_BYTES {
            flush_sb(
                sb,
                &mut out_names,
                &mut out_writers,
                &mut sb_raw[sb],
                &mut comp_buf,
                &mut comp,
                &mut sb_prev_local[sb],
                &mut sb_prev_id[sb],
            )?;
        }
        if let Some(next) = read_staged_way(&mut readers[ri])? {
            heap.push(Reverse((next.id, ri)));
            heads[ri] = Some(next);
        }
    }
    for sb in 0..total_sb {
        flush_sb(
            sb,
            &mut out_names,
            &mut out_writers,
            &mut sb_raw[sb],
            &mut comp_buf,
            &mut comp,
            &mut sb_prev_local[sb],
            &mut sb_prev_id[sb],
        )?;
        if let Some(w) = out_writers[sb].take() {
            w.finish()?;
        }
    }
    flush_meta(
        &mut meta_rr,
        &mut meta_out_names,
        &mut meta_out_writers,
        &mut meta_raw,
        &mut comp_buf,
        &mut comp,
        &mut meta_prev_local,
        &mut meta_px,
        &mut meta_py,
    )?;
    for w in meta_out_writers.into_iter().flatten() {
        w.finish()?;
    }
    drop(readers);
    for name in run_names {
        budget.remove_file(&name);
    }
    Ok((out_names, meta_out_names))
}

pub(super) struct Stage4Output {
    pub(super) sp: SpatialPartition,
    pub(super) way_sb_names: Vec<Option<String>>,
    pub(super) way_meta_names: Vec<Option<String>>,
    pub(super) way_leaf_weights: FxHashMap<u32, u64>,
    pub(super) rel_way_lookup: Vec<(i64, u32, [i32; 4])>,
    pub(super) num_resolved_ways: usize,
    pub(super) omitted_ways: u64,
    pub(super) ways_sorted: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stage4(
    t0: Instant,
    input: &File,
    dictionary: &Dictionary,
    node_store: &CompactNodeStore,
    block_locs: &[PbfBlockLoc],
    wanted_way_ids: &[i64],
    is_feature_bits: &AtomicBitSet,
    used_by_way_bits: &AtomicBitSet,
    way_link_bits: &AtomicBitSet,
    mut fused_stage41_opt: Option<FusedStage41>,
    zooms: TileZooms,
    budget: &MemoryBudget,
    workers: usize,
    force_ss: bool,
) -> Result<Stage4Output> {
    let target_sp_buckets = if node_store.len >= 1_000_000_000 {
        512
    } else {
        128
    };
    let sp = SpatialPartition::from_samples(&node_store.spatial_samples, zooms, target_sp_buckets);
    let total_sb = sp.total_buckets();
    let way_blocks: Vec<PbfBlockLoc> = block_locs
        .iter()
        .copied()
        .filter(|b| (b.flags & BLOCK_HAS_WAYS) != 0)
        .collect();
    let max_batch_verts = (budget.way_batch_bytes() / 40).clamp(65_536, 200_000_000);
    let mut omitted_ways = 0u64;
    let mut num_resolved_ways = 0usize;
    let mut ways_sorted = true;
    let mut prev_way_id: Option<i64> = None;
    let mut way_batch_num = 0usize;
    let mut way_leaf_weights: FxHashMap<u32, u64> = FxHashMap::default();
    let mut rel_way_lookup: Vec<(i64, u32, [i32; 4])> = Vec::with_capacity(wanted_way_ids.len());

    let mut wb_cursor = 0usize;
    let mut reqs: Vec<WayReq> = Vec::new();
    let mut radix_scratch: Vec<WayReq> = Vec::new();
    let mut resolved_xy: Vec<AtomicU64> = Vec::new();
    let mut resolved_meta: Vec<AtomicU64> = Vec::new();

    type SpatialWayFrameBatch = Vec<(u16, u32, bool, u32, Vec<u8>)>;
    type WayMetaFrameBatch = Vec<(u32, bool, u32, Vec<u8>)>;
    let mut way_sb_names: Vec<Option<String>> = vec![None; total_sb];
    let mut way_meta_names: Vec<Option<String>> = vec![None; WAY_META_SHARDS];
    let use_single_sweep = (node_store.disk_bytes() > budget.limit_bytes() || force_ss)
        && node_store.has_id_rank()
        && !way_blocks.is_empty();

    std::thread::scope(|writer_scope| -> Result<()> {
        let (ftx, frx) =
            std::sync::mpsc::sync_channel::<(SpatialWayFrameBatch, WayMetaFrameBatch)>(2);
        let names_ref = &mut way_sb_names;
        let meta_names_ref = &mut way_meta_names;
        let writer_handle = writer_scope.spawn(move || -> Result<()> {
            let wbuf_cap = (8 * 1024 * 1024 / total_sb.max(1)).clamp(16 * 1024, 128 * 1024);
            let mut writers: Vec<Option<SpillWriter<'_>>> = (0..total_sb).map(|_| None).collect();
            let mut meta_writers: Vec<Option<SpillWriter<'_>>> =
                (0..WAY_META_SHARDS).map(|_| None).collect();
            let mut meta_rr = 0usize;
            while let Ok((frames, meta_frames)) = frx.recv() {
                for (sb_u16, rlen, is_comp, base_wfi, payload) in frames {
                    let sb = usize::from(sb_u16);
                    if writers[sb].is_none() {
                        let name = format!("ext_way_sb_{sb}.spill");
                        let w = budget.create_spill_writer(&name, wbuf_cap)?;
                        names_ref[sb] = Some(name);
                        writers[sb] = Some(w);
                    }
                    write_frame_raw(
                        writers[sb].as_mut().unwrap(),
                        rlen,
                        is_comp,
                        base_wfi,
                        &payload,
                    )?;
                }
                for (rlen, is_comp, base_wfi, payload) in meta_frames {
                    let ms = meta_rr % WAY_META_SHARDS;
                    meta_rr += 1;
                    if meta_writers[ms].is_none() {
                        let name = format!("ext_way_meta_{ms}.spill");
                        let w = budget.create_spill_writer(&name, 64 * 1024)?;
                        meta_names_ref[ms] = Some(name);
                        meta_writers[ms] = Some(w);
                    }
                    write_frame_raw(
                        meta_writers[ms].as_mut().unwrap(),
                        rlen,
                        is_comp,
                        base_wfi,
                        &payload,
                    )?;
                }
            }
            for w in writers.into_iter().flatten() {
                w.finish()?;
            }
            for w in meta_writers.into_iter().flatten() {
                w.finish()?;
            }
            Ok(())
        });

        let decode_way_wave =
            |wave: &[PbfBlockLoc], keep_tags: bool| -> Result<Vec<DecodedWayPart>> {
                par_decode_pbf_blocks(
                    input,
                    wave,
                    workers,
                    || (Vec::new(), Vec::new(), Vec::new()),
                    |data, scratch, (wout, rout, tout)| {
                        pbf::decode_ways_from_block(
                            data, dictionary, keep_tags, scratch, wout, rout, tout,
                        )
                    },
                )
            };

        let loop_res: Result<()> = (|| {
            let merge_assembled = |assembled: Vec<AssembledWayChunk>,
                                   omitted_ways: &mut u64,
                                   num_resolved_ways: &mut usize,
                                   ways_sorted: &mut bool,
                                   prev_way_id: &mut Option<i64>,
                                   way_leaf_weights: &mut FxHashMap<u32, u64>,
                                   rel_way_lookup: &mut Vec<(i64, u32, [i32; 4])>|
             -> Result<bool> {
                let mut batch_frames: SpatialWayFrameBatch = Vec::new();
                let mut batch_meta_frames: WayMetaFrameBatch = Vec::new();
                for chunk in assembled {
                    *omitted_ways += chunk.omitted;
                    if let Some(dup) = chunk.dup_id {
                        anyhow::bail!("duplicate OSM way ID {dup}");
                    }
                    if chunk.count == 0 {
                        continue;
                    }
                    if let Some(prev) = *prev_way_id {
                        ensure!(
                            chunk.first_id != prev,
                            "duplicate OSM way ID {}",
                            chunk.first_id
                        );
                        if chunk.first_id < prev {
                            *ways_sorted = false;
                        }
                    }
                    if !chunk.sorted {
                        *ways_sorted = false;
                    }
                    *prev_way_id = Some(chunk.last_id);
                    let base_idx = *num_resolved_ways as u32;
                    for (sb, rlen, is_comp, payload) in chunk.frames {
                        batch_frames.push((sb, rlen, is_comp, base_idx, payload));
                    }
                    for (rlen, is_comp, payload) in chunk.meta_frames {
                        batch_meta_frames.push((rlen, is_comp, base_idx, payload));
                    }
                    for (c, w) in chunk.leaf_weights {
                        *way_leaf_weights.entry(c).or_insert(0) += w;
                    }
                    if *ways_sorted {
                        for (wid, local_idx, bounds) in chunk.rel_ways {
                            rel_way_lookup.push((wid, base_idx + local_idx, bounds));
                        }
                    }
                    *num_resolved_ways += chunk.count as usize;
                }
                if (!batch_frames.is_empty() || !batch_meta_frames.is_empty())
                    && ftx.send((batch_frames, batch_meta_frames)).is_err()
                {
                    return Ok(false);
                }
                Ok(true)
            };

            let sub_wave = (workers * 4).max(4);
            let decode_way_batch = |cursor: &mut usize,
                                    limit: usize,
                                    max_verts: usize,
                                    slot_offset: &mut usize,
                                    wave_parts: &mut Vec<WayPart>|
             -> Result<u64> {
                wave_parts.clear();
                let mut verts = 0usize;
                let mut omitted_deg = 0u64;
                while *cursor < limit && verts < max_verts {
                    let end = (*cursor + sub_wave).min(limit);
                    let parts = decode_way_wave(&way_blocks[*cursor..end], true)?;
                    *cursor = end;
                    for (ways, refs, tags) in parts {
                        verts += refs.len();
                        let slot_start = *slot_offset;
                        let (slots, deg) = count_part_slots(&ways, &refs);
                        *slot_offset += slots;
                        omitted_deg += deg;
                        wave_parts.push(WayPart {
                            ways,
                            refs,
                            tags,
                            slot_start,
                        });
                    }
                }
                Ok(omitted_deg)
            };

            if !use_single_sweep {
                // Engine 1: Single-decode Sort-Batch-Merge directly over `WayPart`s.
                let mut wave_parts: Vec<WayPart> = Vec::new();
                while wb_cursor < way_blocks.len() {
                    let mut total_slots = 0usize;
                    let batch_omitted_deg = decode_way_batch(
                        &mut wb_cursor,
                        way_blocks.len(),
                        max_batch_verts,
                        &mut total_slots,
                        &mut wave_parts,
                    )?;

                    if total_slots == 0 {
                        omitted_ways += batch_omitted_deg;
                        continue;
                    }

                    // Populate packed 12-byte `reqs` in parallel directly from `wave_parts`.
                    reqs.resize(total_slots, WayReq::new(0, 0));
                    let fill_part_reqs = |pchunk: &[WayPart], dst: &mut [WayReq]| {
                        let base0 = pchunk[0].slot_start;
                        for part in pchunk {
                            let mut slot = part.slot_start;
                            for w in &part.ways {
                                let raw_refs =
                                    &part.refs[w.ref_start..w.ref_start + w.ref_len as usize];
                                let Some((len, _)) = filter_way_refs(raw_refs, w.is_area_if_closed)
                                else {
                                    continue;
                                };
                                for &nid in &raw_refs[..len] {
                                    dst[slot - base0] = WayReq::new(nid, slot as u32);
                                    slot += 1;
                                }
                            }
                        }
                    };
                    if workers <= 1 || wave_parts.len() <= 1 {
                        fill_part_reqs(&wave_parts, &mut reqs);
                    } else {
                        let per = wave_parts.len().div_ceil(workers).max(1);
                        let mut rest_reqs = reqs.as_mut_slice();
                        let mut segs = Vec::with_capacity(workers);
                        let n_parts = wave_parts.len();
                        let mut pi = 0usize;
                        while pi < n_parts {
                            let pe = (pi + per).min(n_parts);
                            let s0 = wave_parts[pi].slot_start;
                            let s1 = if pe < n_parts {
                                wave_parts[pe].slot_start
                            } else {
                                total_slots
                            };
                            let (seg, tail) = rest_reqs.split_at_mut(s1 - s0);
                            rest_reqs = tail;
                            segs.push((&wave_parts[pi..pe], seg));
                            pi = pe;
                        }
                        std::thread::scope(|scope| {
                            for (pchunk, seg) in segs {
                                scope.spawn(move || fill_part_reqs(pchunk, seg));
                            }
                        });
                    }

                    par_radix_sort_by_u64(
                        &mut reqs,
                        &mut radix_scratch,
                        WayReq::new(0, 0),
                        |r| (r.nid() as u64) ^ (1u64 << 63),
                        workers,
                    );
                    prepare_resolved_buffers(
                        &mut resolved_xy,
                        &mut resolved_meta,
                        total_slots,
                        workers,
                    );
                    resolve_way_batch_nodes(
                        node_store,
                        &reqs,
                        is_feature_bits,
                        &resolved_xy[..total_slots],
                        &resolved_meta[..total_slots],
                        workers,
                    )?;

                    let assembled = assemble_way_parts_parallel(
                        &wave_parts,
                        &resolved_xy[..total_slots],
                        WayNodeLookup::Meta(&resolved_meta[..total_slots]),
                        used_by_way_bits,
                        way_link_bits,
                        wanted_way_ids,
                        &sp,
                        workers,
                    )?;
                    if !merge_assembled(
                        assembled,
                        &mut omitted_ways,
                        &mut num_resolved_ways,
                        &mut ways_sorted,
                        &mut prev_way_id,
                        &mut way_leaf_weights,
                        &mut rel_way_lookup,
                    )? {
                        break;
                    }
                    way_batch_num += 1;
                    progress!(
                        t0,
                        "Stage 4 batch {way_batch_num}: {wb_cursor}/{} way blocks, {num_resolved_ways} ways resolved",
                        way_blocks.len()
                    );
                }
                return Ok(());
            }

            // Engine 2: Single-Sweep External Stage 4 Join (with `NodeIdRank`).
            const WRES_FRAME_RECS: usize = 32_768;
            const WRES_READ_BATCH_BYTES: usize = 64 * 1024 * 1024;
            let pass_c_max_verts =
                ((budget.limit_bytes() / 256) as usize).clamp(1_000_000, 64_000_000);

            let num_shards = node_store.num_shards();
            let (f41, fused_41) = if let Some(f41) = fused_stage41_opt.take() {
                (f41, true)
            } else {
                let mut scatterer = Phase41Scatterer::new(node_store, budget, workers);
                while wb_cursor < way_blocks.len() {
                    let end = (wb_cursor + sub_wave).min(way_blocks.len());
                    let parts = match decode_way_wave(&way_blocks[wb_cursor..end], false) {
                        Ok(p) => p,
                        Err(e) => {
                            scatterer.discard();
                            return Err(e);
                        }
                    };
                    if let Err(e) = scatterer.scatter_wave(&parts, end - wb_cursor, node_store) {
                        scatterer.discard();
                        return Err(e);
                    }
                    wb_cursor = end;
                }
                (scatterer.finish(node_store)?, false)
            };
            let FusedStage41 {
                batches,
                mut wreq_names,
                wreq_counts,
                total_scattered_verts,
            } = f41;

            let active_shards: Vec<usize> =
                (0..num_shards).filter(|&s| wreq_counts[s] > 0).collect();
            progress!(
                t0,
                "Stage 4.1 done: {}{} batches, {total_scattered_verts} vertices scattered across {} shards",
                if fused_41 { "[fused in Stage 1] " } else { "" },
                batches.len(),
                active_shards.len()
            );

            // Phase 4.2: EXACTLY ONE double-buffered sweep of `nodes_compact` shards
            // -> slot-sorted columnar compressed `ext_wres_b{b}.spill`.
            let num_batches = batches.len();
            let mut wres_names: Vec<Option<String>> = vec![None; num_batches];
            let wres_wbuf_cap = (8 * 1024 * 1024 / num_batches.max(1)).clamp(32 * 1024, 256 * 1024);
            let mut wres_writers: Vec<Option<BufWriter<File>>> =
                (0..num_batches).map(|_| None).collect();
            for (b, batch) in batches.iter().enumerate() {
                if batch.resolved_count > 0 {
                    let name = format!("ext_wres_b{b}.spill");
                    let f = budget.create_file(&name)?;
                    wres_names[b] = Some(name);
                    wres_writers[b] = Some(BufWriter::with_capacity(wres_wbuf_cap, f));
                }
            }

            let slice_cap = ((budget.limit_bytes() / 16) / 12).clamp(65_536, 96_000_000) as usize;
            let mut slice_reqs: Vec<ShardNidxReq> = Vec::new();
            let mut slice_scratch: Vec<ShardNidxReq> = Vec::new();
            let mut slice_payload_bytes: Vec<u8> = Vec::new();
            let mut slice_frame_descs: Vec<(u32, u32, u32, bool, usize, usize)> = Vec::new();

            let phase42_res: Result<()> = if active_shards.is_empty() {
                for w in wres_writers.into_iter().flatten() {
                    let _ = w.into_inner().map_err(|e| e.into_error())?;
                }
                Ok(())
            } else {
                let active_ref = active_shards.as_slice();
                std::thread::scope(|pscope| {
                    let (shard_tx, shard_rx) =
                        std::sync::mpsc::sync_channel::<(usize, Option<Vec<u8>>)>(1);
                    let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
                    let _ = free_tx.send(Vec::new());
                    let _ = free_tx.send(Vec::new());
                    type WresFrameMsg = (usize, u32, u32, bool, Vec<u8>);
                    let (wres_tx, wres_rx) = std::sync::mpsc::sync_channel::<WresFrameMsg>(64);

                    let wres_writer_handle = pscope.spawn(move || -> Result<()> {
                        let mut writers = wres_writers;
                        while let Ok((b, cnt, raw_len, is_comp, payload)) = wres_rx.recv() {
                            write_frame_raw(
                                writers[b].as_mut().unwrap(),
                                raw_len,
                                is_comp,
                                cnt,
                                &payload,
                            )?;
                        }
                        for w in writers.into_iter().flatten() {
                            let _ = w.into_inner().map_err(|e| e.into_error())?;
                        }
                        Ok(())
                    });

                    let prefetcher = pscope.spawn(move || -> Result<()> {
                        for &s in active_ref {
                            if node_store.is_shard_in_memory(s) {
                                if shard_tx.send((s, None)).is_err() {
                                    break;
                                }
                                continue;
                            }
                            let Ok(mut buf) = free_rx.recv() else {
                                break;
                            };
                            node_store.read_shard_bytes(s, &mut buf)?;
                            if shard_tx.send((s, Some(buf))).is_err() {
                                break;
                            }
                        }
                        Ok(())
                    });

                    let consume_res: Result<()> = (|| {
                        while let Ok((s, opt_buf)) = shard_rx.recv() {
                            let shard_slice: &[u8] = match opt_buf.as_deref() {
                                Some(b) => b,
                                None => node_store.shard_as_slice(s).unwrap(),
                            };
                            let (sc0, _sc1) = node_store.shard_chunk_range(s);
                            if let Some(wname) = wreq_names[s].take() {
                                {
                                    let mut rdr = sequential_reader(budget.open_read(&wname)?)?;
                                    loop {
                                        slice_payload_bytes.clear();
                                        slice_frame_descs.clear();
                                        let mut slice_total = 0usize;
                                        let mut hdr = [0u8; 16];
                                        while slice_total < slice_cap
                                            && read_exact_hdr_or_eof(&mut rdr, &mut hdr)?
                                        {
                                            let batch_id =
                                                u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                                            let cnt =
                                                u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                                            let raw_len =
                                                u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                                            let comp_len =
                                                u32::from_le_bytes(hdr[12..16].try_into().unwrap());
                                            let is_comp = comp_len != 0;
                                            let plen =
                                                if is_comp { comp_len } else { raw_len } as usize;
                                            let start = slice_payload_bytes.len();
                                            slice_payload_bytes.resize(start + plen, 0);
                                            rdr.read_exact(
                                                &mut slice_payload_bytes[start..start + plen],
                                            )?;
                                            slice_frame_descs.push((
                                                batch_id,
                                                cnt,
                                                raw_len,
                                                is_comp,
                                                start,
                                                start + plen,
                                            ));
                                            slice_total += cnt as usize;
                                        }
                                        if slice_total == 0 {
                                            break;
                                        }

                                        slice_reqs.resize(
                                            slice_total,
                                            ShardNidxReq {
                                                local_nidx: 0,
                                                slot: 0,
                                                batch_id: 0,
                                            },
                                        );
                                        let payload_all = slice_payload_bytes.as_slice();
                                        let decode_frames =
                                            |descs: &[(u32, u32, u32, bool, usize, usize)],
                                             dst: &mut [ShardNidxReq]|
                                             -> Result<()> {
                                                let mut dec = FrameDecompressor::new()?;
                                                let mut raw_buf = Vec::new();
                                                let mut out_pos = 0usize;
                                                for &(
                                                    batch_id,
                                                    cnt,
                                                    raw_len,
                                                    is_comp,
                                                    st,
                                                    en,
                                                ) in descs
                                                {
                                                    let bytes = dec.decode_or_borrow(
                                                        &payload_all[st..en],
                                                        raw_len as usize,
                                                        is_comp,
                                                        &mut raw_buf,
                                                    )?;
                                                    let mut pos = 0usize;
                                                    let mut prev_nidx = 0i64;
                                                    let mut slot = 0usize;
                                                    for _ in 0..cnt {
                                                        prev_nidx +=
                                                            read_svarint_slice(bytes, &mut pos);
                                                        slot += read_uvarint_slice(bytes, &mut pos)
                                                            as usize;
                                                        dst[out_pos] = ShardNidxReq {
                                                            local_nidx: prev_nidx as u32,
                                                            slot: slot as u32,
                                                            batch_id,
                                                        };
                                                        out_pos += 1;
                                                    }
                                                    debug_assert_eq!(pos, bytes.len());
                                                }
                                                debug_assert_eq!(out_pos, dst.len());
                                                Ok(())
                                            };

                                        if workers <= 1 || slice_frame_descs.len() < 4 {
                                            decode_frames(&slice_frame_descs, &mut slice_reqs)?;
                                        } else {
                                            let per =
                                                slice_frame_descs.len().div_ceil(workers).max(1);
                                            let mut rest_dst = slice_reqs.as_mut_slice();
                                            let mut jobs = Vec::with_capacity(workers);
                                            for dch in slice_frame_descs.chunks(per) {
                                                let need: usize =
                                                    dch.iter().map(|d| d.1 as usize).sum();
                                                let (seg, tail) = rest_dst.split_at_mut(need);
                                                rest_dst = tail;
                                                jobs.push((dch, seg));
                                            }
                                            let res: Vec<Result<()>> =
                                                std::thread::scope(|scope| {
                                                    let mut handles =
                                                        Vec::with_capacity(jobs.len());
                                                    for (dch, seg) in jobs {
                                                        handles.push(scope.spawn(move || {
                                                            decode_frames(dch, seg)
                                                        }));
                                                    }
                                                    handles
                                                        .into_iter()
                                                        .map(|h| h.join().unwrap())
                                                        .collect()
                                                });
                                            for r in res {
                                                r?;
                                            }
                                        }

                                        par_radix_sort_by_u64(
                                            &mut slice_reqs,
                                            &mut slice_scratch,
                                            ShardNidxReq {
                                                local_nidx: 0,
                                                slot: 0,
                                                batch_id: 0,
                                            },
                                            |r| u64::from(r.local_nidx),
                                            workers,
                                        );

                                        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
                                        let mut ri = 0usize;
                                        let n_reqs = slice_reqs.len();
                                        while ri < n_reqs {
                                            let rel_ci =
                                                (slice_reqs[ri].local_nidx as usize) >> CHUNK_SHIFT;
                                            let next_nidx = ((rel_ci + 1) << CHUNK_SHIFT) as u32;
                                            let rstart = ri;
                                            let mut step = 1usize;
                                            while ri + step < n_reqs
                                                && slice_reqs[ri + step].local_nidx < next_nidx
                                            {
                                                ri += step;
                                                step <<= 1;
                                            }
                                            let hi = (ri + step).min(n_reqs);
                                            let rend = ri
                                                + slice_reqs[ri..hi]
                                                    .partition_point(|r| r.local_nidx < next_nidx);
                                            spans.push((sc0 + rel_ci, rstart, rend));
                                            ri = rend;
                                        }

                                        let reqs_ref = slice_reqs.as_slice();
                                        let wres_tx_ref = &wres_tx;
                                        let _ = par_try_map_chunks(&spans, 3, workers, |group| {
                                            let mut xs = [0i32; CHUNK_NODES];
                                            let mut ys = [0i32; CHUNK_NODES];
                                            let mut comp = FrameCompressor::new()?;
                                            let mut raw_buf =
                                                Vec::with_capacity(WRES_FRAME_RECS * 6);
                                            let mut comp_buf = Vec::new();
                                            let mut b_recs: Vec<Vec<(u32, i32, i32)>> =
                                                (0..num_batches).map(|_| Vec::new()).collect();

                                            let flush_batch = |b: usize,
                                                               recs: &mut Vec<(u32, i32, i32)>,
                                                               raw: &mut Vec<u8>,
                                                               comp: &mut FrameCompressor,
                                                               comp_buf: &mut Vec<u8>|
                                             -> Result<()> {
                                                if recs.is_empty() {
                                                    return Ok(());
                                                }
                                                recs.sort_unstable_by_key(|&(slot, _, _)| slot);
                                                let cnt = recs.len() as u32;
                                                raw.clear();
                                                let mut pslot = 0u32;
                                                for &(slot, _, _) in recs.iter() {
                                                    varint(raw, u64::from(slot - pslot));
                                                    pslot = slot;
                                                }
                                                let mut px = 0i32;
                                                for &(_, x, _) in recs.iter() {
                                                    signed(raw, i64::from(x) - i64::from(px));
                                                    px = x;
                                                }
                                                let mut py = 0i32;
                                                for &(_, _, y) in recs.iter() {
                                                    signed(raw, i64::from(y) - i64::from(py));
                                                    py = y;
                                                }
                                                let (raw_len, compressed, payload) =
                                                    comp.compress_frame(raw, comp_buf)?;
                                                recs.clear();
                                                wres_tx_ref
                                                    .send((b, cnt, raw_len, compressed, payload))
                                                    .map_err(|_| {
                                                        anyhow::anyhow!(
                                                            "Stage 4.2 wres writer terminated"
                                                        )
                                                    })?;
                                                Ok(())
                                            };

                                            for &(ci, rstart, rend) in group {
                                                let count = node_store.decode_xy_chunk_from_slice(
                                                    ci,
                                                    shard_slice,
                                                    &mut xs,
                                                    &mut ys,
                                                );
                                                for &req in &reqs_ref[rstart..rend] {
                                                    let off = (req.local_nidx as usize)
                                                        & (CHUNK_NODES - 1);
                                                    debug_assert!(off < count);
                                                    let b = req.batch_id as usize;
                                                    let recs = &mut b_recs[b];
                                                    recs.push((req.slot, xs[off], ys[off]));
                                                    if recs.len() >= WRES_FRAME_RECS {
                                                        flush_batch(
                                                            b,
                                                            recs,
                                                            &mut raw_buf,
                                                            &mut comp,
                                                            &mut comp_buf,
                                                        )?;
                                                    }
                                                }
                                            }
                                            for (b, recs) in b_recs.iter_mut().enumerate() {
                                                flush_batch(
                                                    b,
                                                    recs,
                                                    &mut raw_buf,
                                                    &mut comp,
                                                    &mut comp_buf,
                                                )?;
                                            }
                                            Ok(())
                                        })?;
                                    }
                                }
                                budget.remove_file(&wname);
                            }
                            if let Some(buf) = opt_buf {
                                let _ = free_tx.send(buf);
                            }
                        }
                        Ok(())
                    })();

                    drop(shard_rx);
                    drop(free_tx);
                    drop(wres_tx);
                    let pf_res = prefetcher
                        .join()
                        .map_err(|_| anyhow::anyhow!("Stage 4.2 prefetcher panicked"))?;
                    let ww_res = wres_writer_handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("Stage 4.2 wres writer panicked"))?;
                    pf_res?;
                    ww_res?;
                    consume_res?;
                    Ok(())
                })
            };
            for name in wreq_names.into_iter().flatten() {
                budget.remove_file(&name);
            }
            drop(slice_reqs);
            drop(slice_scratch);
            drop(slice_payload_bytes);
            drop(slice_frame_descs);
            if let Err(err) = phase42_res {
                for name in wres_names.into_iter().flatten() {
                    budget.remove_file(&name);
                }
                return Err(err);
            }
            progress!(
                t0,
                "Stage 4.2 done: single node-store sweep resolved {} shards into {} batches",
                active_shards.len(),
                batches.len()
            );

            // Phase 4.3: per-batch streaming scatter into `resolved_xy` + parallel way assembly.
            let phase43_res: Result<()> = (|| {
                for (b, batch) in batches.iter().enumerate() {
                    let wres_name = wres_names[b].take();
                    if batch.total_slots == 0 {
                        if let Some(name) = wres_name {
                            budget.remove_file(&name);
                        }
                        omitted_ways += batch.omitted_degenerate;
                        continue;
                    }

                    if resolved_xy.len() < batch.total_slots {
                        resolved_xy.resize_with(batch.total_slots, || AtomicU64::new(0));
                    }
                    let rxy_slice = &resolved_xy[..batch.total_slots];

                    let mut total_scattered = 0usize;
                    if let Some(name) = wres_name {
                        type WresChunk = (Vec<u8>, Vec<FrameDesc>);
                        let rdr_file = budget.open_read(&name)?;
                        let scatter_res: Result<usize> =
                            std::thread::scope(|sscope| -> Result<usize> {
                                let (ctx, crx) =
                                    std::sync::mpsc::sync_channel::<Result<WresChunk>>(1);
                                let (ftx_c, frx_c) = std::sync::mpsc::sync_channel::<WresChunk>(2);
                                let _ = ftx_c.send((Vec::new(), Vec::new()));
                                let _ = ftx_c.send((Vec::new(), Vec::new()));

                                let rdr_handle = sscope.spawn(move || {
                                    let mut rdr =
                                        BufReader::with_capacity(2 * 1024 * 1024, rdr_file);
                                    let mut hdr = [0u8; 12];
                                    loop {
                                        let Ok((mut cbytes, mut cdescs)) = frx_c.recv() else {
                                            break;
                                        };
                                        cbytes.clear();
                                        cdescs.clear();
                                        let read_ok: Result<()> = (|| {
                                            while cbytes.len() < WRES_READ_BATCH_BYTES
                                                && read_exact_hdr_or_eof(&mut rdr, &mut hdr)?
                                            {
                                                let raw_len = u32::from_le_bytes(
                                                    hdr[0..4].try_into().unwrap(),
                                                );
                                                let comp_len = u32::from_le_bytes(
                                                    hdr[4..8].try_into().unwrap(),
                                                );
                                                let cnt = u32::from_le_bytes(
                                                    hdr[8..12].try_into().unwrap(),
                                                );
                                                let plen =
                                                    if comp_len == 0 { raw_len } else { comp_len }
                                                        as usize;
                                                let start = cbytes.len();
                                                cbytes.resize(start + plen, 0);
                                                rdr.read_exact(&mut cbytes[start..start + plen])?;
                                                cdescs.push(FrameDesc {
                                                    blob_idx: 0,
                                                    raw_len,
                                                    comp_len,
                                                    meta: cnt,
                                                    start,
                                                    end: start + plen,
                                                });
                                            }
                                            Ok(())
                                        })(
                                        );
                                        match read_ok {
                                            Ok(()) => {
                                                if cdescs.is_empty() {
                                                    break;
                                                }
                                                if ctx.send(Ok((cbytes, cdescs))).is_err() {
                                                    break;
                                                }
                                            }
                                            Err(e) => {
                                                let _ = ctx.send(Err(e));
                                                break;
                                            }
                                        }
                                    }
                                });

                                let mut scattered = 0usize;
                                let consume_res: Result<()> = (|| {
                                    while let Ok(chunk_res) = crx.recv() {
                                        let (cbytes, cdescs) = chunk_res?;
                                        let chunk_all = cbytes.as_slice();
                                        let counts =
                                            par_try_map_chunks(&cdescs, 3, workers, |descs| {
                                                let mut dec = FrameDecompressor::new()?;
                                                let mut raw_buf = Vec::new();
                                                let mut slots_tmp: Vec<u32> =
                                                    Vec::with_capacity(WRES_FRAME_RECS);
                                                let mut xs_tmp: Vec<i32> =
                                                    Vec::with_capacity(WRES_FRAME_RECS);
                                                let mut cnt_sum = 0usize;
                                                for d in descs {
                                                    let bytes = dec.decode_or_borrow(
                                                        &chunk_all[d.start..d.end],
                                                        d.raw_len as usize,
                                                        d.comp_len != 0,
                                                        &mut raw_buf,
                                                    )?;
                                                    let n = d.meta as usize;
                                                    slots_tmp.clear();
                                                    xs_tmp.clear();
                                                    let mut pos = 0usize;
                                                    let mut pslot = 0u32;
                                                    for _ in 0..n {
                                                        pslot += read_uvarint_slice(bytes, &mut pos)
                                                            as u32;
                                                        slots_tmp.push(pslot);
                                                    }
                                                    let mut px = 0i32;
                                                    for _ in 0..n {
                                                        px = (i64::from(px)
                                                            + read_svarint_slice(bytes, &mut pos))
                                                            as i32;
                                                        xs_tmp.push(px);
                                                    }
                                                    let mut py = 0i32;
                                                    for i in 0..n {
                                                        py = (i64::from(py)
                                                            + read_svarint_slice(bytes, &mut pos))
                                                            as i32;
                                                        rxy_slice[slots_tmp[i] as usize].store(
                                                            pack_xy(xs_tmp[i], py),
                                                            Ordering::Relaxed,
                                                        );
                                                    }
                                                    debug_assert_eq!(pos, bytes.len());
                                                    cnt_sum += n;
                                                }
                                                Ok(cnt_sum)
                                            })?;
                                        scattered += counts.into_iter().sum::<usize>();
                                        let _ = ftx_c.send((cbytes, cdescs));
                                    }
                                    Ok(())
                                })();
                                drop(crx);
                                drop(ftx_c);
                                let rdr_join = rdr_handle
                                    .join()
                                    .map_err(|_| anyhow::anyhow!("Stage 4.3 wres reader panicked"));
                                consume_res?;
                                rdr_join?;
                                Ok(scattered)
                            });
                        budget.remove_file(&name);
                        total_scattered = scatter_res?;
                    }
                    ensure!(
                        total_scattered == batch.resolved_count,
                        "Stage 4.3 scatter mismatch in batch {b}: {total_scattered} != {}",
                        batch.resolved_count
                    );

                    let mut pass_c_cursor = batch.wb_start;
                    let mut pass_c_slot_offset = 0usize;
                    let mut writer_alive = true;
                    let mut wave_parts: Vec<WayPart> = Vec::new();
                    while pass_c_cursor < batch.wb_end {
                        let _ = decode_way_batch(
                            &mut pass_c_cursor,
                            batch.wb_end,
                            pass_c_max_verts,
                            &mut pass_c_slot_offset,
                            &mut wave_parts,
                        )?;
                        let assembled = assemble_way_parts_parallel(
                            &wave_parts,
                            rxy_slice,
                            WayNodeLookup::IdRank {
                                nodes: node_store,
                                is_feature_bits,
                            },
                            used_by_way_bits,
                            way_link_bits,
                            wanted_way_ids,
                            &sp,
                            workers,
                        )?;
                        if !merge_assembled(
                            assembled,
                            &mut omitted_ways,
                            &mut num_resolved_ways,
                            &mut ways_sorted,
                            &mut prev_way_id,
                            &mut way_leaf_weights,
                            &mut rel_way_lookup,
                        )? {
                            writer_alive = false;
                            break;
                        }
                    }
                    if !writer_alive {
                        break;
                    }
                    ensure!(
                        pass_c_slot_offset == batch.total_slots,
                        "Stage 4.1/4.3 slot mismatch in batch {b}: {pass_c_slot_offset} != {}",
                        batch.total_slots
                    );
                    way_batch_num += 1;
                    progress!(
                        t0,
                        "Stage 4.3 batch {way_batch_num}/{}: {}/{} way blocks, {num_resolved_ways} ways resolved",
                        batches.len(),
                        batch.wb_end,
                        way_blocks.len()
                    );
                }
                Ok(())
            })();
            for name in wres_names.into_iter().flatten() {
                budget.remove_file(&name);
            }
            phase43_res
        })();
        drop(ftx);
        let write_res = writer_handle
            .join()
            .map_err(|_| anyhow::anyhow!("Stage 4 way writer panicked"))?;
        write_res?;
        loop_res?;
        Ok(())
    })?;

    if let Some(f41) = fused_stage41_opt {
        for name in f41.wreq_names.into_iter().flatten() {
            budget.remove_file(&name);
        }
    }
    if !ways_sorted && num_resolved_ways > 1 {
        for name in way_meta_names.drain(..).flatten() {
            budget.remove_file(&name);
        }
        let (sorted_sb, sorted_meta) = sort_staged_ways_spatial(
            way_sb_names,
            &sp,
            wanted_way_ids,
            &mut way_leaf_weights,
            &mut rel_way_lookup,
            budget,
            workers,
        )?;
        way_sb_names = sorted_sb;
        way_meta_names = sorted_meta;
    }

    Ok(Stage4Output {
        sp,
        way_sb_names,
        way_meta_names,
        way_leaf_weights,
        rel_way_lookup,
        num_resolved_ways,
        omitted_ways,
        ways_sorted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_way_parts_finds_wanted_way_after_omitted_out_of_order_first_way() -> Result<()> {
        // Way 100 is listed first in the chunk, has a missing vertex (so it is omitted),
        // and is followed by valid way 50 which is referenced by a relation (`wanted_slice`).
        // Lazily initializing `wanted_cur` on the first surviving way ensures way 50 is found.
        let part = WayPart {
            ways: vec![
                ExtRawWay {
                    id: 100,
                    ref_start: 0,
                    ref_len: 2,
                    tag_start: 0,
                    tag_len: 0,
                    is_area_if_closed: false,
                },
                ExtRawWay {
                    id: 50,
                    ref_start: 2,
                    ref_len: 2,
                    tag_start: 0,
                    tag_len: 0,
                    is_area_if_closed: false,
                },
            ],
            refs: vec![1, 999, 1, 2],
            tags: Vec::new(),
            slot_start: 0,
        };
        let resolved_xy = vec![
            AtomicU64::new(pack_xy(10, 20)),
            AtomicU64::new(0),
            AtomicU64::new(pack_xy(10, 20)),
            AtomicU64::new(pack_xy(30, 40)),
        ];
        let resolved_meta = vec![
            AtomicU64::new(VERT_FOUND_BIT),
            AtomicU64::new(0), // missing node 999 -> way 100 omitted
            AtomicU64::new(VERT_FOUND_BIT),
            AtomicU64::new(VERT_FOUND_BIT | 1),
        ];
        let used_by_way = AtomicBitSet::new(4);
        let way_link = AtomicBitSet::new(4);
        let sp = SpatialPartition::from_samples(&FxHashMap::default(), TileZooms::Consecutive, 4);
        let wanted = [50i64, 100];

        let chunks = assemble_way_parts_parallel(
            &[part],
            &resolved_xy,
            WayNodeLookup::Meta(&resolved_meta),
            &used_by_way,
            &way_link,
            &wanted,
            &sp,
            1,
        )?;
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].count, 1);
        assert_eq!(chunks[0].omitted, 1);
        assert!(chunks[0].sorted);
        assert_eq!(chunks[0].rel_ways, vec![(50, 0, [10, 20, 30, 40])]);
        Ok(())
    }
}
