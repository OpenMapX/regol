//! Parallel sorting, scoped work-distribution, PBF block decoding, and chunk-span helpers.
use crate::build::pbf::{self, DecodeScratch, PbfBlockLoc};
use anyhow::Result;
use flate2::Decompress;
use std::fs::File;

#[inline]
pub(super) fn par_sort_by_key<T: Send, K: Ord + Send>(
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

/// 100% safe parallel 8-bit LSD radix sort over any `Copy + Send` item keyed on a `u64`.
/// Skips constant byte positions (so OSM IDs < 2^40 or `u32` shard-local indices run in
/// at most 4-5 passes) and uses disjoint `split_at_mut` per-thread bucket slices for
/// contention-free parallel scatter.
///
/// For signed `i64` keys, pass `|x| (id as u64) ^ (1u64 << 63)` to preserve signed order
/// while keeping the top bit constant for all non-negative IDs.
pub(super) fn par_radix_sort_by_u64<T: Copy + Send + Sync>(
    items: &mut Vec<T>,
    scratch: &mut Vec<T>,
    default: T,
    key: fn(T) -> u64,
    workers: usize,
) {
    let n = items.len();
    if n < 32_768 || workers <= 1 {
        items.sort_unstable_by_key(|&x| key(x));
        return;
    }
    let t_count = workers.min(n / 16_384).max(1);
    let chunk_size = n.div_ceil(t_count);
    let (or_mask, and_mask) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t_count);
        for ch in items.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut or_m = 0u64;
                let mut and_m = u64::MAX;
                for &item in ch {
                    let k = key(item);
                    or_m |= k;
                    and_m &= k;
                }
                (or_m, and_m)
            }));
        }
        let mut or_m = 0u64;
        let mut and_m = u64::MAX;
        for h in handles {
            let (co, ca) = h.join().unwrap();
            or_m |= co;
            and_m &= ca;
        }
        (or_m, and_m)
    });
    let diff_mask = or_mask ^ and_mask;
    if diff_mask == 0 {
        return;
    }

    let mut shifts = [0u32; 8];
    let mut npasses = 0usize;
    for s in (0..64u32).step_by(8) {
        if ((diff_mask >> s) & 0xff) != 0 {
            shifts[npasses] = s;
            npasses += 1;
        }
    }

    scratch.resize(n, default);
    for &shift in &shifts[..npasses] {
        let src: &[T] = items.as_slice();
        let hists: Vec<[usize; 256]> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_count);
            for ch in src.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut h = [0usize; 256];
                    for &item in ch {
                        h[((key(item) >> shift) & 0xff) as usize] += 1;
                    }
                    h
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let num_chunks = hists.len();
        let mut per_thread: Vec<Vec<&mut [T]>> =
            (0..num_chunks).map(|_| Vec::with_capacity(256)).collect();
        let mut rest: &mut [T] = scratch.as_mut_slice();
        for b in 0..256 {
            for (ti, h) in hists.iter().enumerate() {
                let (seg, tail) = rest.split_at_mut(h[b]);
                rest = tail;
                per_thread[ti].push(seg);
            }
        }

        std::thread::scope(|scope| {
            for (src_ch, mut my_slices) in src.chunks(chunk_size).zip(per_thread) {
                scope.spawn(move || {
                    let mut cursors = [0usize; 256];
                    for &item in src_ch {
                        let b = ((key(item) >> shift) & 0xff) as usize;
                        let c = cursors[b];
                        my_slices[b][c] = item;
                        cursors[b] = c + 1;
                    }
                });
            }
        });
        std::mem::swap(items, scratch);
    }
}

/// Map contiguous index subranges of `[start..end)` across up to `workers` threads,
/// collecting results in order.
pub(super) fn par_try_map_range<R: Send>(
    start: usize,
    end: usize,
    min_chunk: usize,
    workers: usize,
    f: impl Fn(usize, usize) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let n = end.saturating_sub(start);
    if n == 0 {
        return Ok(Vec::new());
    }
    if workers <= 1 || n <= min_chunk {
        return Ok(vec![f(start, end)?]);
    }
    let per = n.div_ceil(workers).max(1);
    let results: Vec<Result<R>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut c0 = start;
        while c0 < end {
            let c1 = (c0 + per).min(end);
            let f_ref = &f;
            handles.push(scope.spawn(move || f_ref(c0, c1)));
            c0 = c1;
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().collect()
}

/// Run `f(c0, c1)` across up to `workers` threads over `[start_ci..end_ci)`.
pub(super) fn par_chunk_subrange(
    start_ci: usize,
    end_ci: usize,
    workers: usize,
    f: impl Fn(usize, usize) -> Result<()> + Sync,
) -> Result<()> {
    par_try_map_range(start_ci, end_ci, 3, workers, f)?;
    Ok(())
}

/// Map contiguous slices of `slice` across up to `workers` threads, collecting results in order.
pub(super) fn par_try_map_chunks<T: Sync, R: Send>(
    slice: &[T],
    min_chunk: usize,
    workers: usize,
    f: impl Fn(&[T]) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    if slice.is_empty() {
        return Ok(Vec::new());
    }
    if workers <= 1 || slice.len() <= min_chunk {
        return Ok(vec![f(slice)?]);
    }
    let per = slice.len().div_ceil(workers).max(min_chunk).max(1);
    let results: Vec<Result<R>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for ch in slice.chunks(per) {
            let f_ref = &f;
            handles.push(scope.spawn(move || f_ref(ch)));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().collect()
}

/// Spawn `workers.min(n_tasks)` threads invoking `f()`, collecting per-worker results.
pub(super) fn par_try_collect_n<R: Send>(
    n_tasks: usize,
    workers: usize,
    f: impl Fn() -> Result<R> + Sync,
) -> Result<Vec<R>> {
    if n_tasks == 0 {
        return Ok(Vec::new());
    }
    if workers <= 1 || n_tasks <= 1 {
        return Ok(vec![f()?]);
    }
    let nthreads = workers.min(n_tasks);
    let results: Vec<Result<R>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(nthreads);
        for _ in 0..nthreads {
            let f_ref = &f;
            handles.push(scope.spawn(f_ref));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().collect()
}

/// Spawn `workers.min(n_tasks)` threads invoking `f()`, propagating the first error.
pub(super) fn par_try_run_n(
    n_tasks: usize,
    workers: usize,
    f: impl Fn() -> Result<()> + Sync,
) -> Result<()> {
    par_try_collect_n(n_tasks, workers, f)?;
    Ok(())
}

/// Read, decompress, and decode a slice of indexed PBF blocks in parallel across `workers` threads.
pub(super) fn par_decode_pbf_blocks<R: Send>(
    input: &File,
    blocks: &[PbfBlockLoc],
    workers: usize,
    init: impl Fn() -> R + Sync,
    decode_one: impl Fn(&[u8], &mut DecodeScratch, &mut R) -> Result<()> + Sync,
) -> Result<Vec<R>> {
    par_try_map_chunks(blocks, 1, workers, |slice| {
        let mut out = init();
        let mut raw = Vec::new();
        let mut dec = Decompress::new(true);
        let mut buf = Vec::new();
        let mut scratch = DecodeScratch::new();
        for &loc in slice {
            let data = pbf::read_indexed_block(input, loc, &mut raw, &mut dec, &mut buf)?;
            decode_one(data, &mut scratch, &mut out)?;
        }
        Ok(out)
    })
}

/// Group a sorted slice of node-ID requests into `(chunk_idx, req_start, req_end)` spans
/// matching `chunk_first_ids` in O(touched_chunks) using exponential + binary search.
pub(super) fn build_chunk_spans<T>(
    reqs: &[T],
    chunk_first_ids: &[i64],
    key: impl Fn(&T) -> i64,
) -> Vec<(usize, usize, usize)> {
    let num_chunks = chunk_first_ids.len();
    if reqs.is_empty() || num_chunks == 0 {
        return Vec::new();
    }
    let start_req = reqs.partition_point(|r| key(r) < chunk_first_ids[0]);
    if start_req >= reqs.len() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    let mut i = start_req;
    let mut cur_chunk = 0usize;
    while i < reqs.len() && cur_chunk < num_chunks {
        let id = key(&reqs[i]);
        if cur_chunk + 1 < num_chunks && chunk_first_ids[cur_chunk + 1] <= id {
            let off = chunk_first_ids[cur_chunk..].partition_point(|&f| f <= id) - 1;
            cur_chunk += off;
        }
        let next_first = if cur_chunk + 1 < num_chunks {
            chunk_first_ids[cur_chunk + 1]
        } else {
            i64::MAX
        };
        let rstart = i;
        let mut step = 1usize;
        while i + step < reqs.len() && key(&reqs[i + step]) < next_first {
            i += step;
            step <<= 1;
        }
        let hi = (i + step).min(reqs.len());
        let end = i + reqs[i..hi].partition_point(|r| key(r) < next_first);
        if end > rstart {
            spans.push((cur_chunk, rstart, end));
        }
        i = end;
        cur_chunk += 1;
    }
    spans
}
