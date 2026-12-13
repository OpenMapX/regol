//! Bounded-RAM, Planet-capable external GOL builder pipeline.
//!
//! Architecture:
//!   1. Stage 0/1: Upfront dictionary sampling (`pbf::sample_dictionary`) + fused single-pass
//!      PBF scan (`stage1_3::run_fused_stage1`) streaming `CompactNodeStore`, node tags,
//!      relations, and Phase 4.1 way-vertex requests; falls back cleanly to exact two-pass
//!      `pbf::pass1_scan_and_nodes` when sampling is disabled (`REGOL_EXACT_DICT=1`) or
//!      input blocks are non-standard.
//!   2. Stage 2: Cascaded hash-partitioned duplicate `(x, y)` detection (`stage1_3`).
//!   3. Stage 3: Pass-2 relation & tagged-node decoding when not fused in Stage 1 (`stage1_3`).
//!   4. Stage 4: Way-node join into Morton spatial buckets (`ext_way_sb_*.spill` &
//!      `ext_way_meta_*.spill`), using single-decode Sort-Batch-Merge when nodes fit in RAM
//!      or Single-Sweep 3-phase join when disk shards exceed the budget (`stage4_ways`).
//!   5. Stage 5: Progressive node emission (`ext_node_sb_*.spill`) with immediate node-shard
//!      reclamation, way weight merge, relation emission (`ext_rel_sb_*.spill`), and parent
//!      index construction (`stage5_emit`).
//!   6. Stage 6: Quadtree `Directory`, fused placement & export marking, wide-only scatter,
//!      and pipelined parallel Morton tile encoding straight into `.gol` (`stage6_tiles`).
mod codec;
mod parallel;
mod stage1_3;
mod stage4_ways;
mod stage5_emit;
mod stage6_tiles;

use super::{
    BuildOptions, BuildReport, TileZooms, compact_nodes::AtomicBitSet, pbf, spill::MemoryBudget,
    worker_count,
};
use anyhow::Result;
use stage1_3::{FusedRelTables, NodeTagPart, mark_shared_xy_compact, run_fused_stage1, run_stage3};
use stage4_ways::{FusedStage41, run_stage4};
use stage5_emit::run_stage5;
use stage6_tiles::run_stage6;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::{fs::File, time::Instant};

macro_rules! progress {
    ($start:expr, $($arg:tt)*) => {
        if crate::build::spill::show_progress() {
            eprintln!("[{:7.1}s] {}", $start.elapsed().as_secs_f64(), format_args!($($arg)*));
        }
    };
}
use progress;

#[cfg(test)]
pub(super) static FORCE_SINGLE_SWEEP_STAGE4: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) static FORCE_FUSED_PASS1_FOR_TEST: AtomicBool = AtomicBool::new(false);

/// Complete bounded-RAM external GOL builder invoked from `build_pbf_with_layout`
/// whenever the input exceeds the memory budget.
pub(super) fn build_external(
    mut input: File,
    output: &mut File,
    options: BuildOptions,
    zooms: TileZooms,
    budget: &MemoryBudget,
) -> Result<BuildReport> {
    let t0 = Instant::now();
    let workers = budget.max_workers(worker_count().min(32));
    progress!(t0, "Starting external GOL build (workers={workers})");

    const FUSED_DICT_MIN_BYTES: u64 = 64 * 1024 * 1024;
    let file_len = input.metadata().map(|m| m.len()).unwrap_or(0);
    let exact_dict_env = std::env::var_os("REGOL_EXACT_DICT").is_some();
    #[cfg(test)]
    let force_ss = FORCE_SINGLE_SWEEP_STAGE4.load(Ordering::Relaxed);
    #[cfg(not(test))]
    let force_ss = false;
    #[cfg(test)]
    let force_fused = FORCE_FUSED_PASS1_FOR_TEST.load(Ordering::Relaxed);
    #[cfg(not(test))]
    let force_fused = false;

    // Stage 0 & 1: Sampled-dict fused Pass 1 with exact two-pass backup.
    let mut fused_rels_opt: Option<FusedRelTables> = None;
    let mut fused_ntags_opt: Option<(Vec<NodeTagPart>, Vec<u64>)> = None;
    let mut fused_stage41_opt: Option<FusedStage41> = None;
    let mut used_fused_stage1 = false;

    let try_fused = !exact_dict_env && (file_len >= FUSED_DICT_MIN_BYTES || force_fused);
    let sampled_dict_opt = if try_fused {
        let min_valid = if force_fused && file_len < FUSED_DICT_MIN_BYTES {
            1
        } else {
            8
        };
        let res = pbf::sample_dictionary(&input, file_len, options, workers, min_valid)?;
        if let Some(ref dict) = res {
            progress!(
                t0,
                "Stage 0 done: sampled dictionary ({} words)",
                dict.words.len()
            );
        }
        res
    } else {
        None
    };

    let (header, dictionary, node_store, block_locs, (xy_dup1, xy_mask)) = if let Some(sdict) =
        sampled_dict_opt
    {
        if let Some(fused) =
            run_fused_stage1(&mut input, file_len, &sdict, budget, workers, force_ss)?
        {
            used_fused_stage1 = true;
            fused_rels_opt = Some(fused.rels);
            fused_ntags_opt = fused.fused_ntags;
            fused_stage41_opt = fused.fused_stage41;
            (
                fused.header,
                sdict,
                fused.node_store,
                fused.block_locs,
                fused.xy_dup,
            )
        } else {
            progress!(
                t0,
                "Stage 1 fused fallback: non-standard block order detected, running exact Pass 1"
            );
            pbf::pass1_scan_and_nodes(&mut input, budget, options)?
        }
    } else {
        pbf::pass1_scan_and_nodes(&mut input, budget, options)?
    };
    progress!(
        t0,
        "Stage 1 done: {}{} nodes ({} chunks, {:.1} MiB total / {:.1} MiB disk, id_rank={}), {} dict words, {} indexed blocks",
        if used_fused_stage1 {
            if fused_stage41_opt.is_some() {
                "[fused+4.1] "
            } else {
                "[fused] "
            }
        } else {
            ""
        },
        node_store.len,
        node_store.num_chunks(),
        node_store.total_bytes() as f64 / (1024.0 * 1024.0),
        node_store.disk_bytes() as f64 / (1024.0 * 1024.0),
        node_store.has_id_rank(),
        dictionary.words.len(),
        block_locs.len()
    );

    let total_nodes = node_store.len;
    let is_feature_bits = AtomicBitSet::new(total_nodes);
    let dup_xy_bits = AtomicBitSet::new(total_nodes);
    let (tagged_bits, fused_ntag_parts_opt) = match fused_ntags_opt {
        Some((parts, words)) => {
            let tb = AtomicBitSet::from_words(words, total_nodes);
            is_feature_bits.or_from(&tb);
            (tb, Some(parts))
        }
        None => (AtomicBitSet::new(total_nodes), None),
    };
    let rel_member_bits = AtomicBitSet::new(total_nodes);
    let used_by_way_bits = AtomicBitSet::new(total_nodes);
    let way_link_bits = AtomicBitSet::new(total_nodes);

    // Stage 2: Duplicate (x, y) detection.
    mark_shared_xy_compact(
        &node_store,
        xy_dup1,
        xy_mask,
        &dup_xy_bits,
        &is_feature_bits,
        workers,
        budget,
    )?;
    progress!(t0, "Stage 2 done: duplicate (x,y) scan complete");

    // Stage 3: Relations & tagged nodes.
    let s3 = run_stage3(
        &input,
        &dictionary,
        &node_store,
        &block_locs,
        fused_rels_opt,
        fused_ntag_parts_opt,
        &is_feature_bits,
        &tagged_bits,
        &rel_member_bits,
        budget,
        workers,
    )?;
    progress!(
        t0,
        "Stage 3 done: {} relations ({} members), {} tagged-node blocks scanned",
        s3.rels.rels.len(),
        s3.rels.members.len(),
        s3.scanned_tnode_blocks
    );

    // Stage 4: Way-node join into Morton spatial buckets.
    let s4 = run_stage4(
        t0,
        &input,
        &dictionary,
        &node_store,
        &block_locs,
        &s3.wanted_way_ids,
        &is_feature_bits,
        &used_by_way_bits,
        &way_link_bits,
        fused_stage41_opt,
        zooms,
        budget,
        workers,
        force_ss,
    )?;
    drop(s3.wanted_way_ids);
    let active_way_sbs = s4.way_sb_names.iter().filter(|o| o.is_some()).count();
    progress!(
        t0,
        "Stage 4 done: {} ways ({} omitted) across {active_way_sbs} spatial buckets (max_zoom={})",
        s4.num_resolved_ways,
        s4.omitted_ways,
        s4.sp.max_leaf_zoom
    );

    // Stage 5: Emit nodes & relations, reclaim all node shards, build parent index.
    let s5 = run_stage5(
        t0,
        node_store,
        is_feature_bits,
        dup_xy_bits,
        tagged_bits,
        rel_member_bits,
        used_by_way_bits,
        way_link_bits,
        s3.ntag_parts,
        s3.rel_node_mem_by_nidx,
        s3.rels,
        s4.way_leaf_weights,
        s4.rel_way_lookup,
        s4.num_resolved_ways,
        s4.ways_sorted,
        &s4.sp,
        &dictionary,
        budget,
        workers,
    )?;

    // Stage 6: Directory, placement, wide scatter, and pipelined parallel tile encoding.
    let tiles = run_stage6(
        t0,
        output,
        &header,
        &dictionary,
        options,
        zooms,
        &s4.sp,
        &s5.node_rank,
        s5.way_base,
        s5.total_features,
        s5.leaf_weights,
        s5.node_sb_names,
        s4.way_sb_names,
        s4.way_meta_names,
        s5.rel_sb_names,
        &s5.parent_pairs,
        &s5.has_parent,
        budget,
        workers,
    )?;

    progress!(
        t0,
        "Done: wrote {} features in {tiles} tiles",
        s5.total_features
    );
    Ok(BuildReport {
        features: s5.total_features as u64,
        tiles,
        omitted_ways: s4.omitted_ways,
        omitted_relations: s5.omitted_relations,
        omitted_members: s5.omitted_members,
    })
}
