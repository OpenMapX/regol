//! Stage 5: Progressive node emission (`ext_node_sb_*.spill`), way weight merge,
//! relation resolution, relation emission (`ext_rel_sb_*.spill`), and parent index construction.
use super::{
    codec::{
        FrameCompressor, LazySpillPool, NODE_FRAME_TARGET_BYTES, SpatialPartition,
        write_compact_node_feat, write_rel_feature_rec,
    },
    parallel::{par_sort_by_key, par_try_map_chunks, par_try_map_range},
    progress,
    stage1_3::{FusedRelTables, NodeTagCursor, NodeTagPart},
};
use crate::build::{
    compact_nodes::{AtomicBitSet, CHUNK_NODES, CompactNodeStore, build_node_rank},
    dictionary::Dictionary,
    directory::cell,
    spill::{BitRank, MemoryBudget},
    strings::FxHashMap,
    tags::{
        count_encoded_tags, encode_tag, relation_is_area_encoded, with_missing_members_encoded,
    },
};
use anyhow::{Result, ensure};
use std::{
    sync::atomic::{AtomicU32, Ordering},
    time::Instant,
};

pub(super) struct Stage5Output {
    pub(super) node_rank: BitRank,
    pub(super) way_base: u32,
    pub(super) total_features: usize,
    pub(super) leaf_weights: FxHashMap<u32, u64>,
    pub(super) node_sb_names: Vec<Option<String>>,
    pub(super) rel_sb_names: Vec<Option<String>>,
    pub(super) parent_pairs: Vec<(u32, u32)>,
    pub(super) has_parent: Vec<u64>,
    pub(super) omitted_relations: u64,
    pub(super) omitted_members: u64,
}

#[inline]
fn merge_bounds(dst: &mut Option<[i32; 4]>, b: [i32; 4]) -> bool {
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
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stage5(
    t0: Instant,
    mut node_store: CompactNodeStore,
    is_feature_bits: AtomicBitSet,
    dup_xy_bits: AtomicBitSet,
    tagged_bits: AtomicBitSet,
    rel_member_bits: AtomicBitSet,
    used_by_way_bits: AtomicBitSet,
    way_link_bits: AtomicBitSet,
    ntag_parts: Vec<NodeTagPart>,
    rel_node_mem_by_nidx: Vec<(u64, u32)>,
    rels: FusedRelTables,
    way_leaf_weights: FxHashMap<u32, u64>,
    mut rel_way_lookup: Vec<(i64, u32, [i32; 4])>,
    num_resolved_ways: usize,
    ways_sorted: bool,
    sp: &SpatialPartition,
    dictionary: &Dictionary,
    budget: &MemoryBudget,
    workers: usize,
) -> Result<Stage5Output> {
    let total_sb = sp.total_buckets();
    let node_rank = build_node_rank(&is_feature_bits, &used_by_way_bits)?;
    let num_node_features = node_rank.total_features();

    // Pre-encode synthetic node tag slices.
    let mut orphan_tags = Vec::new();
    encode_tag(&mut orphan_tags, "geodesk:orphan", "yes", dictionary);
    let mut dup_tags = Vec::new();
    encode_tag(&mut dup_tags, "geodesk:duplicate", "yes", dictionary);
    let mut both_tags = Vec::new();
    encode_tag(&mut both_tags, "geodesk:duplicate", "yes", dictionary);
    encode_tag(&mut both_tags, "geodesk:orphan", "yes", dictionary);

    let mut rel_node_mem_target: FxHashMap<u32, (u32, [i32; 4])> =
        FxHashMap::with_capacity_and_hasher(rel_node_mem_by_nidx.len(), Default::default());

    // Stage 5a: Progressive shard waves emitting compact node features directly into
    // `ext_node_sb_*.spill` and deleting completed node shards & node-tag shards early.
    type NodeEmitOut = (FxHashMap<u32, u64>, Vec<(u32, u32, [i32; 4])>);
    let rmem_slice = rel_node_mem_by_nidx.as_slice();
    let orphan_ref = orphan_tags.as_slice();
    let dup_ref = dup_tags.as_slice();
    let both_ref = both_tags.as_slice();

    let mut leaf_weights: FxHashMap<u32, u64> = FxHashMap::default();
    let node_sb_wbuf = (8 * 1024 * 1024 / total_sb.max(1)).clamp(8 * 1024, 64 * 1024);
    let node_sb_pool = LazySpillPool::new(budget, "ext_node_sb", total_sb, 0, node_sb_wbuf);
    let num_shards = node_store.num_shards();
    let num_waves = num_shards.clamp(1, 4);
    let shards_per_wave = num_shards.div_ceil(num_waves).max(1);
    let mut next_ntag_delete = 0usize;

    if num_shards > 0 {
        for wave_idx in 0..num_waves {
            let s0 = wave_idx * shards_per_wave;
            if s0 >= num_shards {
                break;
            }
            let s1 = (s0 + shards_per_wave).min(num_shards);
            let wc0 = node_store.shard_chunk_range(s0).0;
            let wc1 = node_store.shard_chunk_range(s1 - 1).1;
            let wave_chunks = wc1 - wc0;
            let emit_workers = if num_node_features < 16_384 || workers <= 1 || wave_chunks < 4 {
                1
            } else {
                workers.min(wave_chunks)
            };
            let active_ntag_parts = &ntag_parts[next_ntag_delete..];
            let store_ref = &node_store;
            let sb_pool_ref = &node_sb_pool;

            let emit_outs: Vec<NodeEmitOut> =
                par_try_map_range(wc0, wc1, 1, emit_workers, |c0, c1| {
                    let mut local_sb_bufs: Vec<Vec<u8>> =
                        (0..total_sb).map(|_| Vec::new()).collect();
                    let mut comp = FrameCompressor::new()?;
                    let mut comp_buf = Vec::new();
                    let mut local_weights: FxHashMap<u32, u64> = FxHashMap::default();
                    let mut local_rel_targets: Vec<(u32, u32, [i32; 4])> = Vec::new();

                    let flush_sb = |sb: usize,
                                    buf: &mut Vec<u8>,
                                    comp: &mut FrameCompressor,
                                    comp_buf: &mut Vec<u8>|
                     -> Result<()> {
                        if buf.is_empty() {
                            return Ok(());
                        }
                        let (raw_len, compressed, payload) =
                            comp.compress_frame_borrowed(buf, comp_buf)?;
                        sb_pool_ref.write_frame(sb, raw_len, compressed, 0, payload)?;
                        buf.clear();
                        Ok(())
                    };

                    let start_nidx = (c0 as u64) * (CHUNK_NODES as u64);
                    let mut rmem_cursor = rmem_slice.partition_point(|&(ni, _)| ni < start_nidx);
                    let mut ntag_cursor =
                        NodeTagCursor::new(active_ntag_parts, budget, start_nidx)?;

                    store_ref.for_each_surviving_in_chunk_range(
                        c0,
                        c1,
                        &node_rank,
                        |nidx, fi, n| {
                            let is_tagged = tagged_bits.get(nidx);
                            let is_dup = dup_xy_bits.get(nidx);
                            let is_wlink = way_link_bits.get(nidx);
                            let is_rmem = rel_member_bits.get(nidx);

                            let mut matched_tags = false;
                            if is_tagged {
                                while let Some(tn) = ntag_cursor.cur_nidx {
                                    if tn < nidx {
                                        ntag_cursor.advance(None)?;
                                    } else {
                                        break;
                                    }
                                }
                                if ntag_cursor.cur_nidx == Some(nidx) {
                                    matched_tags = true;
                                }
                            }

                            let tag_slice: &[u8] = if matched_tags {
                                ntag_cursor.cur_bytes.as_slice()
                            } else if is_dup {
                                if !is_wlink && !is_rmem {
                                    both_ref
                                } else {
                                    dup_ref
                                }
                            } else if is_rmem {
                                &[]
                            } else {
                                orphan_ref
                            };

                            let mut flags = 0u16;
                            if is_dup {
                                flags |= 256;
                            }
                            if is_wlink {
                                flags |= 32;
                            }
                            let bounds = [n.x, n.y, n.x, n.y];
                            while rmem_cursor < rmem_slice.len()
                                && rmem_slice[rmem_cursor].0 == nidx
                            {
                                let mi = rmem_slice[rmem_cursor].1;
                                local_rel_targets.push((mi, fi, bounds));
                                rmem_cursor += 1;
                            }
                            let c = cell(bounds);
                            let tag_count = u64::from(count_encoded_tags(tag_slice));
                            *local_weights.entry(c).or_insert(0) += 64 + tag_count * 16;
                            let sb = sp.bucket_of_cell(c);
                            write_compact_node_feat(
                                &mut local_sb_bufs[sb],
                                fi,
                                n.id * 4,
                                flags,
                                n.x,
                                n.y,
                                tag_slice,
                            )?;
                            if local_sb_bufs[sb].len() >= NODE_FRAME_TARGET_BYTES {
                                flush_sb(sb, &mut local_sb_bufs[sb], &mut comp, &mut comp_buf)?;
                            }
                            if matched_tags {
                                ntag_cursor.advance(None)?;
                            }
                            Ok(())
                        },
                    )?;
                    for (sb, buf) in local_sb_bufs.iter_mut().enumerate() {
                        flush_sb(sb, buf, &mut comp, &mut comp_buf)?;
                    }
                    Ok((local_weights, local_rel_targets))
                })?;

            for (lw, rts) in emit_outs {
                for (c, w) in lw {
                    *leaf_weights.entry(c).or_insert(0) += w;
                }
                for (mi, fi, bounds) in rts {
                    rel_node_mem_target.insert(mi, (fi, bounds));
                }
            }

            for s in s0..s1 {
                node_store.drop_shard(s, budget);
            }
            let wave_end_nidx = (wc1 as u64) * (CHUNK_NODES as u64);
            while next_ntag_delete < ntag_parts.len()
                && ntag_parts[next_ntag_delete].last_nidx < wave_end_nidx
            {
                budget.remove_file(&ntag_parts[next_ntag_delete].name);
                next_ntag_delete += 1;
            }
        }
    }

    let node_sb_names = node_sb_pool.finish_all()?;
    let mut next_fi = num_node_features as u32;

    // Reclaim remaining node shards, bitsets, and node-tag spill files immediately.
    node_store.drop_all_shards(budget);
    drop(node_store);
    drop(is_feature_bits);
    drop(dup_xy_bits);
    drop(tagged_bits);
    drop(rel_member_bits);
    drop(used_by_way_bits);
    drop(way_link_bits);
    drop(rel_node_mem_by_nidx);
    for p in &ntag_parts[next_ntag_delete..] {
        budget.remove_file(&p.name);
    }
    drop(ntag_parts);
    let active_node_sbs = node_sb_names.iter().filter(|o| o.is_some()).count();
    progress!(
        t0,
        "Stage 5a done: {num_node_features} node features emitted across {active_node_sbs} spatial buckets; reclaimed all node shards"
    );

    // Stage 5b: merge precomputed way weights + rel-way targets (zero disk I/O).
    let way_base = next_fi;
    ensure!(
        u64::from(way_base) + (num_resolved_ways as u64) < u64::from(u32::MAX),
        "dataset exceeds 4 billion features"
    );
    for (c, w) in way_leaf_weights {
        *leaf_weights.entry(c).or_insert(0) += w;
    }
    for (_, fi, _) in &mut rel_way_lookup {
        *fi += way_base;
    }
    next_fi += num_resolved_ways as u32;
    progress!(
        t0,
        "Stage 5b done: {} ways, captured {} rel-way targets (ways_sorted={ways_sorted})",
        next_fi - way_base,
        rel_way_lookup.len()
    );

    // Stage 5c: resolve relations, propagate nested bounds, emit `ext_rel_sb_*.spill`.
    let rel_base = next_fi;
    let raw_rels = rels.rels;
    let raw_members = rels.members;
    let raw_rel_tags = rels.tags;
    let raw_rel_local_roles = rels.local_roles;
    let mut rel_bounds: Vec<Option<[i32; 4]>> = vec![None; raw_rels.len()];
    let member_target: Vec<AtomicU32> = (0..raw_members.len())
        .map(|_| AtomicU32::new(u32::MAX))
        .collect();

    let raw_rels_ref = raw_rels.as_slice();
    let raw_members_ref = raw_members.as_slice();
    let rnode_ref = &rel_node_mem_target;
    let rway_ref = rel_way_lookup.as_slice();
    let mt_ref = member_target.as_slice();

    let resolve_rel_chunk =
        |base_ri: usize, rb_chunk: &mut [Option<[i32; 4]>]| -> Vec<(usize, usize)> {
            let mut edges = Vec::new();
            for (off, dst_b) in rb_chunk.iter_mut().enumerate() {
                let ri = base_ri + off;
                let r = raw_rels_ref[ri];
                let end = r.mem_start + r.mem_len as usize;
                for mi in r.mem_start..end {
                    let m = raw_members_ref[mi];
                    match m.kind {
                        0 => {
                            if let Some(&(fidx, bounds)) = rnode_ref.get(&(mi as u32)) {
                                mt_ref[mi].store(fidx, Ordering::Relaxed);
                                merge_bounds(dst_b, bounds);
                            }
                        }
                        1 => {
                            if let Ok(pos) =
                                rway_ref.binary_search_by_key(&m.child_id, |&(id, _, _)| id)
                            {
                                let (_, fidx, bounds) = rway_ref[pos];
                                mt_ref[mi].store(fidx, Ordering::Relaxed);
                                merge_bounds(dst_b, bounds);
                            }
                        }
                        _ => {
                            if let Ok(child_ri) =
                                raw_rels_ref.binary_search_by_key(&m.child_id, |rr| rr.id)
                            {
                                mt_ref[mi].store(child_ri as u32, Ordering::Relaxed);
                                edges.push((ri, child_ri));
                            }
                        }
                    }
                }
            }
            edges
        };

    let mut nested_edges: Vec<(usize, usize)> = if workers <= 1 || raw_rels.len() < 4096 {
        resolve_rel_chunk(0, &mut rel_bounds)
    } else {
        let per = raw_rels.len().div_ceil(workers).max(1024);
        let edge_parts: Vec<Vec<(usize, usize)>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (ci, rb_chunk) in rel_bounds.chunks_mut(per).enumerate() {
                let base_ri = ci * per;
                let f = &resolve_rel_chunk;
                handles.push(scope.spawn(move || f(base_ri, rb_chunk)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let total_e: usize = edge_parts.iter().map(Vec::len).sum();
        let mut all_edges = Vec::with_capacity(total_e);
        for mut ep in edge_parts {
            all_edges.append(&mut ep);
        }
        all_edges
    };
    drop(rel_node_mem_target);
    drop(rel_way_lookup);
    nested_edges.sort_unstable();
    nested_edges.dedup();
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

    let mut raw_rel_to_feat: Vec<u32> = vec![u32::MAX; raw_rels.len()];
    let mut omitted_relations = 0u64;
    let mut surviving_rels: Vec<usize> = Vec::with_capacity(raw_rels.len());
    for (ri, bounds) in rel_bounds.iter().enumerate() {
        if bounds.is_some() {
            ensure!(
                u64::from(rel_base) + (surviving_rels.len() as u64) < u64::from(u32::MAX),
                "dataset exceeds 4 billion features"
            );
            raw_rel_to_feat[ri] = rel_base + surviving_rels.len() as u32;
            surviving_rels.push(ri);
        } else {
            omitted_relations += 1;
        }
    }

    let mut omitted_members = 0u64;
    for (ri, r) in raw_rels.iter().enumerate() {
        if rel_bounds[ri].is_none() {
            let end = r.mem_start + r.mem_len as usize;
            for mi in r.mem_start..end {
                let m = raw_members[mi];
                let t = member_target[mi].load(Ordering::Relaxed);
                let alive = match m.kind {
                    0 | 1 => t != u32::MAX,
                    _ => t != u32::MAX && raw_rel_to_feat[t as usize] != u32::MAX,
                };
                if !alive {
                    omitted_members += 1;
                }
            }
        }
    }

    let outer_code = dictionary.code("outer").map(u32::from);
    next_fi += surviving_rels.len() as u32;
    let rel_sb_wbuf = (8 * 1024 * 1024 / total_sb.max(1)).clamp(8 * 1024, 64 * 1024);
    let rel_sb_pool = LazySpillPool::new(budget, "ext_rel_sb", total_sb, 0, rel_sb_wbuf);
    let rel_pool_ref = &rel_sb_pool;
    let raw_rel_tags_ref = raw_rel_tags.as_slice();
    let raw_rel_local_roles_ref = raw_rel_local_roles.as_slice();
    let rel_bounds_ref = rel_bounds.as_slice();
    let rrf_ref = raw_rel_to_feat.as_slice();

    type RelEmitOut = (u64, Vec<(u32, u32)>, FxHashMap<u32, u64>);
    let rel_emit_outs: Vec<RelEmitOut> =
        par_try_map_chunks(&surviving_rels, 1024, workers, |ris| {
            let mut local_omitted = 0u64;
            let mut local_parents: Vec<(u32, u32)> = Vec::new();
            let mut local_weights: FxHashMap<u32, u64> = FxHashMap::default();
            let mut local_sb_bufs: Vec<Vec<u8>> = (0..total_sb).map(|_| Vec::new()).collect();
            let mut updated_tags = Vec::new();
            let mut out_members: Vec<(u32, u32, u16)> = Vec::new();

            let flush_rel_sb = |sb: usize, buf: &mut Vec<u8>| -> Result<()> {
                if !buf.is_empty() {
                    rel_pool_ref.write_all(sb, buf)?;
                    buf.clear();
                }
                Ok(())
            };

            for &ri in ris {
                let r = raw_rels_ref[ri];
                let parent_fidx = rrf_ref[ri];
                let end = r.mem_start + r.mem_len as usize;
                let mut missing = 0u64;
                let mut has_outer = false;
                out_members.clear();
                for mi in r.mem_start..end {
                    let m = raw_members_ref[mi];
                    let t = mt_ref[mi].load(Ordering::Relaxed);
                    let child_fidx = match m.kind {
                        0 | 1 => t,
                        _ => {
                            if t == u32::MAX {
                                u32::MAX
                            } else {
                                rrf_ref[t as usize]
                            }
                        }
                    };
                    if child_fidx == u32::MAX {
                        local_omitted += 1;
                        missing += 1;
                    } else {
                        if (m.role_code_or_off & 0x8000_0000) == 0
                            && Some(m.role_code_or_off) == outer_code
                        {
                            has_outer = true;
                        }
                        out_members.push((child_fidx, m.role_code_or_off, m.local_role_len));
                        local_parents.push((child_fidx, parent_fidx));
                    }
                }
                let orig_tags = &raw_rel_tags_ref[r.tag_start..r.tag_start + r.tag_len as usize];
                let tag_slice = if missing > 0 {
                    with_missing_members_encoded(orig_tags, missing, dictionary, &mut updated_tags);
                    updated_tags.as_slice()
                } else {
                    orig_tags
                };
                let mut rflags = 16u16;
                if has_outer && relation_is_area_encoded(tag_slice, dictionary) {
                    rflags |= 2;
                }
                let bounds = rel_bounds_ref[ri].unwrap();
                let c = cell(bounds);
                let tag_count = u64::from(count_encoded_tags(tag_slice));
                *local_weights.entry(c).or_insert(0) += 64 + tag_count * 16;
                let sb = sp.bucket_of_cell(c);
                write_rel_feature_rec(
                    &mut local_sb_bufs[sb],
                    parent_fidx,
                    r.id * 4 + 2,
                    rflags,
                    bounds,
                    tag_slice,
                    &out_members,
                    raw_rel_local_roles_ref,
                )?;
                if local_sb_bufs[sb].len() >= 64 * 1024 {
                    flush_rel_sb(sb, &mut local_sb_bufs[sb])?;
                }
            }
            for (sb, buf) in local_sb_bufs.iter_mut().enumerate() {
                flush_rel_sb(sb, buf)?;
            }
            Ok((local_omitted, local_parents, local_weights))
        })?;

    let rel_sb_names = rel_sb_pool.finish_all()?;
    let total_parent_pairs: usize = rel_emit_outs.iter().map(|(_, p, _)| p.len()).sum();
    let mut parent_pairs: Vec<(u32, u32)> = Vec::with_capacity(total_parent_pairs);
    for (om, mut pp, lw) in rel_emit_outs {
        omitted_members += om;
        parent_pairs.append(&mut pp);
        for (c, w) in lw {
            *leaf_weights.entry(c).or_insert(0) += w;
        }
    }

    par_sort_by_key(&mut parent_pairs, |&pair| pair, workers);
    parent_pairs.dedup();

    let total_features = next_fi as usize;
    let mut has_parent = vec![0u64; total_features.div_ceil(64)];
    for &(child_fi, _) in &parent_pairs {
        let i = child_fi as usize;
        has_parent[i >> 6] |= 1u64 << (i & 63);
    }

    Ok(Stage5Output {
        node_rank,
        way_base,
        total_features,
        leaf_weights,
        node_sb_names,
        rel_sb_names,
        parent_pairs,
        has_parent,
        omitted_relations,
        omitted_members,
    })
}
