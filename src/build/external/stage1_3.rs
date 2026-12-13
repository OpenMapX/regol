//! Stages 1, 2, and 3: Fused Pass 1, duplicate `(x, y)` detection, relation & tagged-node decoding.
use super::{
    codec::{pack_xy, read_exact_hdr_or_eof, unpack_xy},
    parallel::{
        build_chunk_spans, par_chunk_subrange, par_decode_pbf_blocks, par_radix_sort_by_u64,
        par_sort_by_key, par_try_map_chunks,
    },
    stage4_ways::{FusedStage41, Phase41Scatterer},
};
use crate::build::{
    compact_nodes::{
        AtomicBitSet, CHUNK_NODES, CompactNodeBuilder, CompactNodeStore, XyBloomFilter, hash_xy,
    },
    dictionary::Dictionary,
    pbf::{
        self, BLOCK_HAS_RELATIONS, BLOCK_HAS_TAGGED_NODES, BLOCK_HAS_WAYS, ExtRawMember,
        ExtRawRelation, PbfBlockLoc,
    },
    spill::{MemoryBudget, advise_dontneed, sequential_reader},
};
use anyhow::{Result, ensure};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

// ---------------------------------------------------------------------------
// Stage 1: Fused single-pass PBF scan (nodes + rels + node tags + Phase 4.1)
// ---------------------------------------------------------------------------

pub(super) struct FusedRelTables {
    pub(super) rels: Vec<ExtRawRelation>,
    pub(super) members: Vec<ExtRawMember>,
    pub(super) tags: Vec<u8>,
    pub(super) local_roles: Vec<u8>,
}

impl FusedRelTables {
    pub(super) fn new() -> Self {
        Self {
            rels: Vec::new(),
            members: Vec::new(),
            tags: Vec::new(),
            local_roles: Vec::new(),
        }
    }

    pub(super) fn merge_chunk(&mut self, c: pbf::ExtRelChunk) -> Result<()> {
        let tbase = self.tags.len();
        let mbase = self.members.len();
        ensure!(
            self.local_roles.len() + c.local_role_bytes.len() < (1 << 31),
            "total local relation role bytes exceed 2 GiB"
        );
        let rbase = self.local_roles.len() as u32;
        self.tags.extend_from_slice(&c.tag_bytes);
        self.local_roles.extend_from_slice(&c.local_role_bytes);
        for mut m in c.members {
            if (m.role_code_or_off & 0x8000_0000) != 0 {
                m.role_code_or_off = ((m.role_code_or_off & 0x7fff_ffff) + rbase) | 0x8000_0000;
            }
            self.members.push(m);
        }
        for mut r in c.rels {
            r.tag_start += tbase;
            r.mem_start += mbase;
            self.rels.push(r);
        }
        Ok(())
    }
}

pub(super) struct FusedPass1Data {
    pub(super) header: pbf::Header,
    pub(super) node_store: CompactNodeStore,
    pub(super) block_locs: Vec<PbfBlockLoc>,
    pub(super) xy_dup: (AtomicBitSet, u64),
    pub(super) rels: FusedRelTables,
    pub(super) fused_ntags: Option<(Vec<NodeTagPart>, Vec<u64>)>,
    pub(super) fused_stage41: Option<FusedStage41>,
}

/// Fused single-pass Stage 1 + Stage 3a (relations) + Stage 3b (tagged nodes) +
/// Phase 4.1 (`ext_wreq` vertex scatter) powered by an upfront sampled `Dictionary`.
///
/// Returns `Ok(None)` cleanly (deleting any partial scratch files) if the input PBF
/// has mixed node+way blocks or interleaved nodes after ways, triggering a seamless
/// fallback to the exact two-pass `pbf::pass1_scan_and_nodes` pipeline.
pub(super) fn run_fused_stage1(
    input: &mut File,
    file_len: u64,
    dictionary: &Dictionary,
    budget: &MemoryBudget,
    workers: usize,
    force_ss: bool,
) -> Result<Option<FusedPass1Data>> {
    let mut node_builder = Some(CompactNodeBuilder::for_file(file_len, budget));
    let mut node_store_opt: Option<CompactNodeStore> = None;
    let xy_bloom = XyBloomFilter::new(file_len, budget);
    let decode_ways = AtomicBool::new(true);

    let mut block_locs: Vec<PbfBlockLoc> = Vec::new();
    let mut rel_tables = FusedRelTables::new();

    let mut fused_ntags_ok = true;
    let mut node_tags_writer = Some(NodeTagShardWriter::new(budget, "ext_node_tags_p"));
    let mut tagged_words: Vec<u64> = Vec::new();
    let mut node_seq = 0usize;
    let mut f41: Option<Phase41Scatterer<'_>> = None;

    let stream_res = pbf::stream_pbf_fused(
        input,
        dictionary,
        budget,
        &decode_ways,
        &xy_bloom,
        |blk| -> Result<bool> {
            if blk.loc.flags != 0 {
                block_locs.push(blk.loc);
            }
            let has_nodes = !blk.nodes.is_empty();
            let has_ways = (blk.loc.flags & BLOCK_HAS_WAYS) != 0;
            let has_rels = (blk.loc.flags & BLOCK_HAS_RELATIONS) != 0;

            if has_nodes && (has_ways || node_store_opt.is_some()) {
                return Ok(false);
            }

            if has_nodes {
                let nb = node_builder.as_mut().unwrap();
                let base_nidx = nb.total_nodes();
                let n_nodes = blk.nodes.len() as u64;
                nb.push_seq(node_seq, blk.nodes_sorted, blk.nodes, budget)?;
                node_seq += 1;
                if fused_ntags_ok {
                    if !nb.is_globally_sorted() {
                        fused_ntags_ok = false;
                        if let Some(w) = node_tags_writer.take() {
                            w.discard();
                        }
                        tagged_words.clear();
                    } else if !blk.tagged_nodes.is_empty() {
                        let need_words = (base_nidx + n_nodes).div_ceil(64) as usize;
                        if tagged_words.len() < need_words {
                            tagged_words.resize(need_words, 0);
                        }
                        let w = node_tags_writer.as_mut().unwrap();
                        for (local_idx, ts, tl) in blk.tagged_nodes {
                            let nidx = base_nidx + u64::from(local_idx);
                            tagged_words[(nidx >> 6) as usize] |= 1u64 << (nidx & 63);
                            w.write_rec(nidx, &blk.node_tag_bytes[ts..ts + tl as usize])?;
                        }
                    }
                }
            }

            if has_ways {
                if node_store_opt.is_none() {
                    let ns = node_builder.take().unwrap().finish(budget)?;
                    let do_41 =
                        (ns.disk_bytes() > budget.limit_bytes() || force_ss) && ns.has_id_rank();
                    if do_41 {
                        f41 = Some(Phase41Scatterer::new(&ns, budget, workers));
                    } else {
                        decode_ways.store(false, Ordering::Relaxed);
                    }
                    node_store_opt = Some(ns);
                }
                if let Some(scatterer) = f41.as_mut() {
                    let ns = node_store_opt.as_ref().unwrap();
                    scatterer.push_block(blk.ways, blk.way_refs, ns)?;
                }
            }

            if has_rels {
                rel_tables.merge_chunk(blk.rels)?;
            }

            Ok(true)
        },
    );

    let cleanup_partial = |nb_opt: &mut Option<CompactNodeBuilder>,
                           ns_opt: &mut Option<CompactNodeStore>,
                           nt_opt: &mut Option<NodeTagShardWriter<'_>>,
                           f41_opt: &mut Option<Phase41Scatterer<'_>>| {
        if let Some(s) = f41_opt.take() {
            s.discard();
        }
        if let Some(w) = nt_opt.take() {
            w.discard();
        }
        if let Some(mut ns) = ns_opt.take() {
            ns.drop_all_shards(budget);
        }
        if let Some(nb) = nb_opt.take() {
            nb.discard(budget);
        }
    };

    let (header, merged_samples, completed) = match stream_res {
        Ok(v) => v,
        Err(e) => {
            cleanup_partial(
                &mut node_builder,
                &mut node_store_opt,
                &mut node_tags_writer,
                &mut f41,
            );
            return Err(e);
        }
    };

    if !completed {
        cleanup_partial(
            &mut node_builder,
            &mut node_store_opt,
            &mut node_tags_writer,
            &mut f41,
        );
        return Ok(None);
    }

    if node_store_opt.is_none() {
        node_store_opt = Some(node_builder.take().unwrap().finish(budget)?);
    }
    node_store_opt
        .as_mut()
        .unwrap()
        .merge_spatial_samples(merged_samples);

    let fused_stage41 = if let Some(scatterer) = f41.take() {
        match scatterer.finish(node_store_opt.as_ref().unwrap()) {
            Ok(data) => Some(data),
            Err(e) => {
                cleanup_partial(
                    &mut node_builder,
                    &mut node_store_opt,
                    &mut node_tags_writer,
                    &mut f41,
                );
                return Err(e);
            }
        }
    } else {
        None
    };

    let fused_ntags = if fused_ntags_ok {
        let parts = node_tags_writer.take().unwrap().finish()?;
        Some((parts, tagged_words))
    } else {
        None
    };

    Ok(Some(FusedPass1Data {
        header,
        node_store: node_store_opt.unwrap(),
        block_locs,
        xy_dup: xy_bloom.into_dup(),
        rels: rel_tables,
        fused_ntags,
        fused_stage41,
    }))
}

// ---------------------------------------------------------------------------
// Stage 2: Duplicate (x, y) detection over CompactNodeStore
// ---------------------------------------------------------------------------

#[inline]
fn hash_xy2(x: i32, y: i32) -> u64 {
    let mut v =
        ((u64::from(y as u32) << 32) | u64::from(x as u32)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    v = (v ^ (v >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    v = (v ^ (v >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    v ^ (v >> 33)
}

fn process_xy_bucket_u64(
    bucket: &mut Vec<(u64, u64)>,
    scratch: &mut Vec<(u64, u64)>,
    dup_bits: &AtomicBitSet,
    is_feature_bits: &AtomicBitSet,
    workers: usize,
) {
    if bucket.len() < 2 {
        return;
    }
    par_radix_sort_by_u64(bucket, scratch, (0, 0), |(k, _)| k, workers);
    let mut i = 0;
    while i + 1 < bucket.len() {
        let xy = bucket[i].0;
        let mut j = i + 1;
        while j < bucket.len() && bucket[j].0 == xy {
            j += 1;
        }
        if j - i > 1 {
            for &(_, nidx) in &bucket[i..j] {
                dup_bits.set(nidx);
                is_feature_bits.set(nidx);
            }
        }
        i = j;
    }
}

pub(super) fn mark_shared_xy_compact(
    nodes: &CompactNodeStore,
    dup1: AtomicBitSet,
    bitset_mask: u64,
    dup_bits: &AtomicBitSet,
    is_feature_bits: &AtomicBitSet,
    workers: usize,
    budget: &MemoryBudget,
) -> Result<()> {
    if nodes.len < 2 {
        return Ok(());
    }
    let dup1_ones = dup1.count_ones();
    if dup1_ones == 0 {
        return Ok(());
    }

    if nodes.len <= 500_000 {
        const BUCKETS: usize = 256;
        let mut buckets: Vec<Vec<(u64, u64)>> = (0..BUCKETS).map(|_| Vec::new()).collect();
        nodes.for_each_xy_in_chunk_range(0, nodes.num_chunks(), |nidx, x, y| {
            let h = hash_xy(x, y);
            if dup1.get(h & bitset_mask) {
                buckets[(h >> 56) as usize].push((pack_xy(x, y), nidx));
            }
            Ok(())
        })?;
        drop(dup1);
        let mut scratch = Vec::new();
        for bucket in &mut buckets {
            process_xy_bucket_u64(bucket, &mut scratch, dup_bits, is_feature_bits, workers);
        }
        return Ok(());
    }

    // Pass 1 (`seen1` -> `dup1`) was already fused into Stage 1 parallel PBF decoding!
    let bitset_bits = bitset_mask + 1;
    let num_chunks = nodes.num_chunks();

    // Optional Pass 2: cascades through an independent `hash_xy2` filter to cut candidates 4-5x.
    let lambda1 = (nodes.len as f64) / (bitset_bits as f64);
    let est_pass1 = ((nodes.len as f64) * (1.0 - (-lambda1).exp()) * 1.2)
        .ceil()
        .max((dup1_ones.saturating_mul(2)) as f64) as u64;

    let (dup2_opt, est_candidates) = if est_pass1.saturating_mul(16) > 4 * 1024 * 1024 * 1024 {
        let seen2 = AtomicBitSet::new(bitset_bits);
        let dup2 = AtomicBitSet::new(bitset_bits);
        let pass1_actual = AtomicU64::new(0);
        par_chunk_subrange(0, num_chunks, workers, |c0, c1| {
            let mut local_p1 = 0u64;
            nodes.for_each_xy_in_chunk_range(c0, c1, |_, x, y| {
                let h1 = hash_xy(x, y);
                if dup1.get(h1 & bitset_mask) {
                    local_p1 += 1;
                    let idx2 = hash_xy2(x, y) & bitset_mask;
                    if seen2.test_and_set(idx2) {
                        dup2.set(idx2);
                    }
                }
                Ok(())
            })?;
            pass1_actual.fetch_add(local_p1, Ordering::Relaxed);
            Ok(())
        })?;
        drop(seen2);
        let dup2_ones = dup2.count_ones();
        if dup2_ones == 0 {
            return Ok(());
        }
        let n2 = pass1_actual.load(Ordering::Relaxed);
        let lambda2 = (n2 as f64) / (bitset_bits as f64);
        let est2 = ((n2 as f64) * (1.0 - (-lambda2).exp()) * 1.25)
            .ceil()
            .max((dup2_ones.saturating_mul(2)) as f64) as u64;
        (Some(dup2), est2.min(n2))
    } else {
        (None, est_pass1.min(nodes.len))
    };

    let target_bucket_bytes =
        (budget.sort_buffer_bytes() / 2).clamp(4 * 1024 * 1024, 256 * 1024 * 1024);
    let est_total_bytes = est_candidates.max(65_536).saturating_mul(16);
    const MAX_TEMP_DISK_BYTES: u64 = 48 * 1024 * 1024 * 1024;
    let waves = (est_total_bytes.div_ceil(MAX_TEMP_DISK_BYTES))
        .next_power_of_two()
        .clamp(1, 16) as usize;
    let wave_bits = waves.trailing_zeros();
    let per_wave_bytes = est_total_bytes.div_ceil(waves as u64) as usize;
    let num_buckets = (per_wave_bytes / target_bucket_bytes.max(1))
        .next_power_of_two()
        .clamp(16, 128);
    let bucket_bits = num_buckets.trailing_zeros();
    let bucket_shift = 64 - wave_bits - bucket_bits;
    let bucket_mask = num_buckets - 1;
    let max_in_ram_items = (target_bucket_bytes / 16).max(65_536);

    let mut radix_scratch: Vec<(u64, u64)> = Vec::new();
    let mut read_chunk = vec![0u8; 16 * 8192];

    for wave in 0..waves {
        let writer_buf = (8 * 1024 * 1024 / num_buckets).clamp(8 * 1024, 64 * 1024);
        let writers: Vec<Mutex<(BufWriter<File>, usize)>> = (0..num_buckets)
            .map(|b| -> Result<_> {
                let f = budget.create_file(&format!("ext_xy_w{wave}_b{b}.spill"))?;
                Ok(Mutex::new((
                    BufWriter::with_capacity(writer_buf, f),
                    0usize,
                )))
            })
            .collect::<Result<_>>()?;

        par_chunk_subrange(0, num_chunks, workers, |c0, c1| {
            let mut local_bufs: Vec<Vec<u8>> = (0..num_buckets)
                .map(|_| Vec::with_capacity(256 * 16))
                .collect();
            let mut local_counts = vec![0usize; num_buckets];
            let flush_bucket = |b: usize, buf: &mut Vec<u8>, cnt: &mut usize| -> Result<()> {
                if !buf.is_empty() {
                    let mut guard = writers[b].lock().unwrap();
                    guard.0.write_all(buf)?;
                    guard.1 += *cnt;
                    buf.clear();
                    *cnt = 0;
                }
                Ok(())
            };
            nodes.for_each_xy_in_chunk_range(c0, c1, |nidx, x, y| {
                let h1 = hash_xy(x, y);
                if !dup1.get(h1 & bitset_mask) {
                    return Ok(());
                }
                if let Some(ref d2) = dup2_opt
                    && !d2.get(hash_xy2(x, y) & bitset_mask)
                {
                    return Ok(());
                }
                if waves > 1 && ((h1 >> (64 - wave_bits)) as usize) != wave {
                    return Ok(());
                }
                let b = ((h1 >> bucket_shift) as usize) & bucket_mask;
                let lb = &mut local_bufs[b];
                lb.extend_from_slice(&pack_xy(x, y).to_le_bytes());
                lb.extend_from_slice(&nidx.to_le_bytes());
                local_counts[b] += 1;
                if local_counts[b] >= 256 {
                    flush_bucket(b, lb, &mut local_counts[b])?;
                }
                Ok(())
            })?;
            for b in 0..num_buckets {
                flush_bucket(b, &mut local_bufs[b], &mut local_counts[b])?;
            }
            Ok(())
        })?;

        let mut bcounts = Vec::with_capacity(num_buckets);
        for m in writers {
            let (bw, cnt) = m.into_inner().unwrap();
            let _ = bw.into_inner().map_err(|e| e.into_error())?;
            bcounts.push(cnt);
        }

        // Overlap 4-way parallel `pread` bucket reads (background thread) with parallel LSD radix sort.
        enum PrefetchedBucket {
            Ready(Vec<(u64, u64)>),
            Oversized(usize, usize),
        }
        std::thread::scope(|bscope| -> Result<()> {
            let (btx, brx) = std::sync::mpsc::sync_channel::<Result<PrefetchedBucket>>(1);
            let (rtx, rrx) = std::sync::mpsc::sync_channel::<Vec<(u64, u64)>>(2);
            let _ = rtx.send(Vec::new());
            let _ = rtx.send(Vec::new());
            let bcounts_ref = bcounts.as_slice();
            let reader_handle = bscope.spawn(move || {
                for (b, &count) in bcounts_ref.iter().enumerate() {
                    let bname = format!("ext_xy_w{wave}_b{b}.spill");
                    if count < 2 {
                        budget.remove_file(&bname);
                        continue;
                    }
                    if count > max_in_ram_items * 2 {
                        if btx.send(Ok(PrefetchedBucket::Oversized(b, count))).is_err() {
                            break;
                        }
                        continue;
                    }
                    let Ok(mut buf) = rrx.recv() else {
                        break;
                    };
                    let res: Result<()> = (|| {
                        let bytes = budget.take_spill_bytes(&bname)?;
                        ensure!(
                            bytes.len() == count * 16,
                            "corrupt Stage 2 xy bucket {bname}: {} != {}",
                            bytes.len(),
                            count * 16
                        );
                        buf.clear();
                        buf.reserve(count);
                        for rec in bytes.as_chunks::<16>().0 {
                            let xy = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                            let nidx = u64::from_le_bytes(rec[8..16].try_into().unwrap());
                            buf.push((xy, nidx));
                        }
                        Ok(())
                    })();
                    match res {
                        Ok(()) => {
                            if btx.send(Ok(PrefetchedBucket::Ready(buf))).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = btx.send(Err(e));
                            break;
                        }
                    }
                }
            });

            let mut sub_bucket: Vec<(u64, u64)> = Vec::new();
            let consume_res: Result<()> = (|| {
                while let Ok(item) = brx.recv() {
                    match item? {
                        PrefetchedBucket::Ready(mut bucket) => {
                            process_xy_bucket_u64(
                                &mut bucket,
                                &mut radix_scratch,
                                dup_bits,
                                is_feature_bits,
                                workers,
                            );
                            let _ = rtx.send(bucket);
                        }
                        PrefetchedBucket::Oversized(b, count) => {
                            let file = budget.open_read(&format!("ext_xy_w{wave}_b{b}.spill"))?;
                            const SUB: usize = 16;
                            let mut sub_writers: Vec<BufWriter<File>> = Vec::with_capacity(SUB);
                            let mut sub_counts = [0usize; SUB];
                            for sb in 0..SUB {
                                let f = budget
                                    .create_file(&format!("ext_xy_w{wave}_b{b}_s{sb}.spill"))?;
                                sub_writers.push(BufWriter::with_capacity(16 * 1024, f));
                            }
                            let mut rdr = sequential_reader(file)?;
                            let mut rem = count;
                            while rem > 0 {
                                let take = rem.min(8192);
                                let slice = &mut read_chunk[..take * 16];
                                rdr.read_exact(slice)?;
                                for rec in slice.as_chunks::<16>().0 {
                                    let xy = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                                    let (x, y) = unpack_xy(xy);
                                    let sb = ((hash_xy(x, y) >> 32) as usize) & (SUB - 1);
                                    sub_writers[sb].write_all(rec)?;
                                    sub_counts[sb] += 1;
                                }
                                rem -= take;
                            }
                            drop(rdr);
                            budget.remove_file(&format!("ext_xy_w{wave}_b{b}.spill"));
                            for (sb, bw) in sub_writers.into_iter().enumerate() {
                                let sf = bw.into_inner().map_err(|e| e.into_error())?;
                                let sc = sub_counts[sb];
                                if sc >= 2 {
                                    let mut srdr = sequential_reader(sf)?;
                                    sub_bucket.clear();
                                    sub_bucket.reserve(sc);
                                    let mut srem = sc;
                                    while srem > 0 {
                                        let take = srem.min(8192);
                                        let slice = &mut read_chunk[..take * 16];
                                        srdr.read_exact(slice)?;
                                        for rec in slice.as_chunks::<16>().0 {
                                            let xy =
                                                u64::from_le_bytes(rec[0..8].try_into().unwrap());
                                            let nidx =
                                                u64::from_le_bytes(rec[8..16].try_into().unwrap());
                                            sub_bucket.push((xy, nidx));
                                        }
                                        srem -= take;
                                    }
                                    drop(srdr);
                                    process_xy_bucket_u64(
                                        &mut sub_bucket,
                                        &mut radix_scratch,
                                        dup_bits,
                                        is_feature_bits,
                                        workers,
                                    );
                                }
                                budget.remove_file(&format!("ext_xy_w{wave}_b{b}_s{sb}.spill"));
                            }
                        }
                    }
                }
                Ok(())
            })();
            drop(brx);
            drop(rtx);
            let reader_join = reader_handle
                .join()
                .map_err(|_| anyhow::anyhow!("Stage 2 xy bucket reader panicked"));
            consume_res?;
            reader_join?;
            Ok(())
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Stage 3: Sorted node-ID resolution, sharded node tags, and Pass-2 decoders
// ---------------------------------------------------------------------------

/// Parallel strictly-ascending chunk sweep resolving a sorted slice of `(node_id, payload)`
/// requests against `CompactNodeStore`. Returns `(nidx, payload)` matches in strictly
/// non-decreasing `nidx` order while invoking `on_found(nidx)` atomically inside workers.
fn resolve_sorted_node_ids_parallel(
    nodes: &CompactNodeStore,
    reqs: &[(i64, u32)],
    workers: usize,
    on_found: impl Fn(u64) + Sync,
) -> Result<Vec<(u64, u32)>> {
    if reqs.is_empty() || nodes.len == 0 {
        return Ok(Vec::new());
    }
    let parts: Vec<Vec<(u64, u32)>> = if nodes.has_id_rank() {
        par_try_map_chunks(reqs, 4096, workers, |slice| {
            let mut out = Vec::with_capacity(slice.len());
            for &(id, payload) in slice {
                if let Some(nidx) = nodes.lookup_nidx(id) {
                    on_found(nidx);
                    out.push((nidx, payload));
                }
            }
            Ok(out)
        })?
    } else {
        let spans = build_chunk_spans(reqs, &nodes.chunk_first_ids, |&(id, _)| id);
        par_try_map_chunks(&spans, 3, workers, |group| {
            let mut raw_buf = Vec::with_capacity(CHUNK_NODES * 10);
            let mut out = Vec::new();
            for &(ci, rstart, rend) in group {
                nodes.resolve_chunk_reqs(
                    ci,
                    &reqs[rstart..rend],
                    &mut raw_buf,
                    |payload, nidx, _| {
                        on_found(nidx);
                        out.push((nidx, payload));
                        Ok(())
                    },
                )?;
            }
            Ok(out)
        })?
    };
    if parts.len() == 1 {
        return Ok(parts.into_iter().next().unwrap());
    }
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total);
    for mut p in parts {
        merged.append(&mut p);
    }
    Ok(merged)
}

pub(super) struct NodeTagPart {
    pub(super) name: String,
    pub(super) last_nidx: u64,
    pub(super) index: Vec<(u64, u64)>, // sparse `(nidx, byte_offset)` every 1024 records
}

pub(super) struct NodeTagShardWriter<'a> {
    budget: &'a MemoryBudget,
    prefix: &'static str,
    writer: Option<BufWriter<File>>,
    cur_name: String,
    cur_bytes: u64,
    cur_count: u64,
    cur_last_nidx: u64,
    cur_index: Vec<(u64, u64)>,
    parts: Vec<NodeTagPart>,
}

impl<'a> NodeTagShardWriter<'a> {
    pub(super) fn new(budget: &'a MemoryBudget, prefix: &'static str) -> Self {
        Self {
            budget,
            prefix,
            writer: None,
            cur_name: String::new(),
            cur_bytes: 0,
            cur_count: 0,
            cur_last_nidx: 0,
            cur_index: Vec::new(),
            parts: Vec::new(),
        }
    }

    pub(super) fn write_rec(&mut self, nidx: u64, tags: &[u8]) -> Result<()> {
        if self.writer.is_none() {
            let name = format!("{}_{}.spill", self.prefix, self.parts.len());
            let f = self.budget.create_file(&name)?;
            self.cur_name = name;
            self.writer = Some(BufWriter::with_capacity(256 * 1024, f));
            self.cur_bytes = 0;
            self.cur_count = 0;
            self.cur_last_nidx = 0;
            self.cur_index.clear();
        }
        if self.cur_count.is_multiple_of(1024) {
            self.cur_index.push((nidx, self.cur_bytes));
        }
        let w = self.writer.as_mut().unwrap();
        w.write_all(&nidx.to_le_bytes())?;
        w.write_all(&(tags.len() as u32).to_le_bytes())?;
        w.write_all(tags)?;
        self.cur_bytes += 12 + tags.len() as u64;
        self.cur_count += 1;
        self.cur_last_nidx = nidx;
        if self.cur_bytes >= self.budget.part_target_bytes() {
            self.flush_part()?;
        }
        Ok(())
    }

    fn flush_part(&mut self) -> Result<()> {
        if let Some(bw) = self.writer.take() {
            let f = bw.into_inner().map_err(|e| e.into_error())?;
            advise_dontneed(&f, 0, self.cur_bytes);
            self.parts.push(NodeTagPart {
                name: std::mem::take(&mut self.cur_name),
                last_nidx: self.cur_last_nidx,
                index: std::mem::take(&mut self.cur_index),
            });
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Vec<NodeTagPart>> {
        self.flush_part()?;
        Ok(self.parts)
    }

    pub(super) fn discard(mut self) {
        if self.writer.take().is_some() && !self.cur_name.is_empty() {
            self.budget.remove_file(&self.cur_name);
        }
        for p in self.parts.drain(..) {
            self.budget.remove_file(&p.name);
        }
    }
}

/// External sort of sharded `ext_node_tags_p*.spill` by `nidx: u64` (only invoked if
/// tagged nodes arrived out of `nidx` order).
fn sort_node_tags_parts(
    parts: Vec<NodeTagPart>,
    budget: &MemoryBudget,
    workers: usize,
) -> Result<Vec<NodeTagPart>> {
    let run_budget = budget.sort_buffer_bytes().max(2 * 1024 * 1024);
    let mut run_buf: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut run_bytes = 0usize;
    let mut run_names = Vec::new();
    let mut run_files = Vec::new();

    let flush = |buf: &mut Vec<(u64, Vec<u8>)>,
                 run_names: &mut Vec<String>,
                 run_files: &mut Vec<File>|
     -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        par_sort_by_key(buf, |&(nidx, _)| nidx, workers);
        let name = format!("ext_ntag_run_{}.spill", run_files.len());
        let mut bw = BufWriter::with_capacity(256 * 1024, budget.create_file(&name)?);
        for (nidx, bytes) in buf.iter() {
            bw.write_all(&nidx.to_le_bytes())?;
            bw.write_all(&(bytes.len() as u32).to_le_bytes())?;
            bw.write_all(bytes)?;
        }
        let f = bw.into_inner().map_err(|e| e.into_error())?;
        run_names.push(name);
        run_files.push(f);
        buf.clear();
        Ok(())
    };

    let read_one = |r: &mut BufReader<File>| -> Result<Option<(u64, Vec<u8>)>> {
        let mut hdr = [0u8; 12];
        if !read_exact_hdr_or_eof(r, &mut hdr)? {
            return Ok(None);
        }
        let nidx = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let mut bytes = vec![0u8; len];
        r.read_exact(&mut bytes)?;
        Ok(Some((nidx, bytes)))
    };

    for part in parts {
        let mut rdr = BufReader::with_capacity(256 * 1024, budget.open_read(&part.name)?);
        while let Some((nidx, bytes)) = read_one(&mut rdr)? {
            run_bytes += 32 + bytes.len();
            run_buf.push((nidx, bytes));
            if run_bytes >= run_budget {
                flush(&mut run_buf, &mut run_names, &mut run_files)?;
                run_bytes = 0;
            }
        }
        drop(rdr);
        budget.remove_file(&part.name);
    }
    flush(&mut run_buf, &mut run_names, &mut run_files)?;

    let mut out_writer = NodeTagShardWriter::new(budget, "ext_node_tags_sorted_p");
    let mut readers: Vec<BufReader<File>> = run_files
        .into_iter()
        .map(sequential_reader)
        .collect::<Result<_>>()?;
    let mut heads: Vec<Option<(u64, Vec<u8>)>> = (0..readers.len()).map(|_| None).collect();
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::with_capacity(readers.len());
    for (ri, r) in readers.iter_mut().enumerate() {
        if let Some((nidx, bytes)) = read_one(r)? {
            heap.push(Reverse((nidx, ri)));
            heads[ri] = Some((nidx, bytes));
        }
    }
    while let Some(Reverse((_, ri))) = heap.pop() {
        let (nidx, bytes) = heads[ri].take().unwrap();
        out_writer.write_rec(nidx, &bytes)?;
        if let Some((nn, nb)) = read_one(&mut readers[ri])? {
            heap.push(Reverse((nn, ri)));
            heads[ri] = Some((nn, nb));
        }
    }
    drop(readers);
    for name in run_names {
        budget.remove_file(&name);
    }
    out_writer.finish()
}

pub(super) struct Stage3Output {
    pub(super) rels: FusedRelTables,
    pub(super) rel_node_mem_by_nidx: Vec<(u64, u32)>,
    pub(super) wanted_way_ids: Vec<i64>,
    pub(super) ntag_parts: Vec<NodeTagPart>,
    pub(super) scanned_tnode_blocks: usize,
}

/// Stage 3: decode relations (if not already decoded in fused Stage 1), resolve relation
/// node members, collect wanted way IDs, and emit sorted sharded node tags.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stage3(
    input: &File,
    dictionary: &Dictionary,
    node_store: &CompactNodeStore,
    block_locs: &[PbfBlockLoc],
    fused_rels_opt: Option<FusedRelTables>,
    fused_ntag_parts_opt: Option<Vec<NodeTagPart>>,
    is_feature_bits: &AtomicBitSet,
    tagged_bits: &AtomicBitSet,
    rel_member_bits: &AtomicBitSet,
    budget: &MemoryBudget,
    workers: usize,
) -> Result<Stage3Output> {
    // Stage 3a: Relations
    let mut rels = if let Some(fused_rels) = fused_rels_opt {
        fused_rels
    } else {
        let rel_blocks: Vec<PbfBlockLoc> = block_locs
            .iter()
            .copied()
            .filter(|b| (b.flags & BLOCK_HAS_RELATIONS) != 0)
            .collect();
        let mut tables = FusedRelTables::new();
        if !rel_blocks.is_empty() {
            let chunks = par_decode_pbf_blocks(
                input,
                &rel_blocks,
                workers,
                pbf::ExtRelChunk::new,
                |data, scratch, chunk| {
                    pbf::decode_relations_from_block(data, dictionary, scratch, chunk)
                },
            )?;
            for c in chunks {
                tables.merge_chunk(c)?;
            }
        }
        tables
    };
    par_sort_by_key(&mut rels.rels, |r| r.id, workers);
    for pair in rels.rels.windows(2) {
        ensure!(
            pair[0].id != pair[1].id,
            "duplicate OSM relation ID {}",
            pair[0].id
        );
    }

    let mut node_mem_reqs: Vec<(i64, u32)> = rels
        .members
        .iter()
        .enumerate()
        .filter_map(|(mi, m)| (m.kind == 0).then_some((m.child_id, mi as u32)))
        .collect();
    par_sort_by_key(&mut node_mem_reqs, |&(id, _)| id, workers);
    let rel_node_mem_by_nidx =
        resolve_sorted_node_ids_parallel(node_store, &node_mem_reqs, workers, |nidx| {
            rel_member_bits.set(nidx);
            is_feature_bits.set(nidx);
        })?;
    drop(node_mem_reqs);

    let mut wanted_way_ids: Vec<i64> = rels
        .members
        .iter()
        .filter_map(|m| (m.kind == 1).then_some(m.child_id))
        .collect();
    par_sort_by_key(&mut wanted_way_ids, |&id| id, workers);
    wanted_way_ids.dedup();

    // Stage 3b: Tagged Nodes
    let (ntag_parts, scanned_tnode_blocks) = if let Some(parts) = fused_ntag_parts_opt {
        (parts, 0usize)
    } else {
        let tnode_blocks: Vec<PbfBlockLoc> = block_locs
            .iter()
            .copied()
            .filter(|b| (b.flags & BLOCK_HAS_TAGGED_NODES) != 0)
            .collect();
        let scanned = tnode_blocks.len();
        let mut node_tags_writer = NodeTagShardWriter::new(budget, "ext_node_tags_p");
        let mut node_tags_sorted = true;
        let mut prev_tagged_nidx: Option<u64> = None;

        if !tnode_blocks.is_empty() {
            let wave_blocks = (workers * 64).max(64);
            for wave in tnode_blocks.chunks(wave_blocks) {
                let parts = par_decode_pbf_blocks(
                    input,
                    wave,
                    workers,
                    || (Vec::<(i64, usize, u32)>::new(), Vec::<u8>::new()),
                    |data, scratch, (nodes_out, tags_out)| {
                        pbf::decode_tagged_nodes_from_block(
                            data, dictionary, scratch, nodes_out, tags_out,
                        )
                    },
                )?;
                let mut batch_nodes: Vec<(i64, usize, u32)> = Vec::new();
                let mut batch_tags: Vec<u8> = Vec::new();
                for (pn, pt) in parts {
                    let base = batch_tags.len();
                    batch_tags.extend_from_slice(&pt);
                    for (id, ts, tl) in pn {
                        batch_nodes.push((id, ts + base, tl));
                    }
                }
                if batch_nodes.is_empty() {
                    continue;
                }
                let mut reqs: Vec<(i64, u32)> = batch_nodes
                    .iter()
                    .enumerate()
                    .map(|(i, &(id, _, _))| (id, i as u32))
                    .collect();
                par_sort_by_key(&mut reqs, |&(id, _)| id, workers);
                let matched =
                    resolve_sorted_node_ids_parallel(node_store, &reqs, workers, |nidx| {
                        tagged_bits.set(nidx);
                        is_feature_bits.set(nidx);
                    })?;
                for (nidx, bi) in matched {
                    if let Some(prev) = prev_tagged_nidx
                        && nidx <= prev
                    {
                        node_tags_sorted = false;
                    }
                    prev_tagged_nidx = Some(nidx);
                    let (_, ts, tl) = batch_nodes[bi as usize];
                    node_tags_writer.write_rec(nidx, &batch_tags[ts..ts + tl as usize])?;
                }
            }
        }
        let mut parts = node_tags_writer.finish()?;
        if !node_tags_sorted {
            parts = sort_node_tags_parts(parts, budget, workers)?;
        }
        (parts, scanned)
    };

    Ok(Stage3Output {
        rels,
        rel_node_mem_by_nidx,
        wanted_way_ids,
        ntag_parts,
        scanned_tnode_blocks,
    })
}

/// Cursor streaming records from sorted `NodeTagPart` shards starting at `start_nidx`.
pub(super) struct NodeTagCursor<'a> {
    parts: &'a [NodeTagPart],
    budget: &'a MemoryBudget,
    part_idx: usize,
    rdr: Option<BufReader<File>>,
    pub(super) cur_nidx: Option<u64>,
    pub(super) cur_bytes: Vec<u8>,
}

impl<'a> NodeTagCursor<'a> {
    pub(super) fn new(
        parts: &'a [NodeTagPart],
        budget: &'a MemoryBudget,
        start_nidx: u64,
    ) -> Result<Self> {
        let part_idx = parts.partition_point(|p| p.last_nidx < start_nidx);
        let mut cursor = Self {
            parts,
            budget,
            part_idx,
            rdr: None,
            cur_nidx: None,
            cur_bytes: Vec::new(),
        };
        cursor.advance(Some(start_nidx))?;
        Ok(cursor)
    }

    pub(super) fn advance(&mut self, seek_nidx: Option<u64>) -> Result<()> {
        loop {
            if self.rdr.is_none() {
                if self.part_idx >= self.parts.len() {
                    self.cur_nidx = None;
                    self.cur_bytes.clear();
                    return Ok(());
                }
                let p = &self.parts[self.part_idx];
                let mut f = self.budget.open_read(&p.name)?;
                if let Some(target) = seek_nidx
                    && !p.index.is_empty()
                {
                    let pos = p.index.partition_point(|&(ni, _)| ni <= target);
                    let off = if pos > 0 { p.index[pos - 1].1 } else { 0 };
                    f.seek(SeekFrom::Start(off))?;
                }
                self.rdr = Some(BufReader::with_capacity(256 * 1024, f));
            }
            let rdr = self.rdr.as_mut().unwrap();
            let mut hdr = [0u8; 12];
            if read_exact_hdr_or_eof(rdr, &mut hdr)? {
                let ni = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                self.cur_bytes.resize(len, 0);
                if len > 0 {
                    rdr.read_exact(&mut self.cur_bytes)?;
                }
                self.cur_nidx = Some(ni);
                return Ok(());
            }
            self.rdr = None;
            self.part_idx += 1;
        }
    }
}
