//! Compact delta-encoded disk-backed node store (`~5.5 bytes/node`) and 64-bit
//! indexed bitsets/rank structures supporting >4 billion OSM nodes (full Planet).
//!
//! Layout of `nodes_compact.spill`:
//!   Sequence of chunks, each containing up to `CHUNK_NODES = 4,096` sorted nodes
//!   organized as up to 64 mini-blocks of `MINI_BLOCK = 64` nodes:
//!     Mini-block:
//!       - `count: u8` (1..=64)
//!       - `first_id: i64` (8 LE bytes)
//!       - `first_x: i32` (4 LE bytes)
//!       - `first_y: i32` (4 LE bytes)
//!       - `count - 1` delta records:
//!           `id_delta: uvarint` (positive `id - prev_id`)
//!           `dx: zigzag_varint` (`i64::from(x) - i64::from(prev_x)`)
//!           `dy: zigzag_varint` (`i64::from(y) - i64::from(prev_y)`)
//!
//! Sparse in-RAM directory stores `(first_id: i64, byte_offset: u64)` per 4,096-node
//! chunk (~36 MB for 9.2B Planet nodes).
use super::{
    signed,
    spill::{
        BitRank, BlobWriter, MemoryBudget, advise_dontneed, read_file_all_fast, read_file_exact_at,
        sequential_reader,
    },
    stage::RawNode,
    strings::FxHashMap,
    varint, worker_count,
};
use anyhow::{Result, ensure};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    fs::File,
    io::Read,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) const CHUNK_NODES: usize = 4096;
const MINI_BLOCK: usize = 64;
/// Cap nodes per shard well below `u32::MAX` so `(nidx - shard_start_nidx)` fits in `u32`.
const MAX_NODES_PER_SHARD: u64 = 2_000_000_000;
const UNSORTED_NODES_FILE: &str = "nodes_unsorted.spill";

fn write_raw_nodes(w: &mut BlobWriter, nodes: &[RawNode]) -> Result<()> {
    let mut enc = [0u8; RawNode::SIZE * 1024];
    for slice in nodes.chunks(1024) {
        for (i, n) in slice.iter().enumerate() {
            n.encode(&mut enc[i * RawNode::SIZE..(i + 1) * RawNode::SIZE]);
        }
        w.append(&enc[..slice.len() * RawNode::SIZE])?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hybrid Roaring-style `NodeIdRank`: O(1) RAM `nid -> nidx` and `select(nidx) -> nid`
// (~1.65 GiB for 11.05B Planet nodes, ~1 KiB for tiny extracts, supports all `i64`).
// ---------------------------------------------------------------------------

#[inline]
fn id_to_u64(id: i64) -> u64 {
    (id as u64) ^ (1u64 << 63)
}

#[inline]
fn u64_to_id(k: u64) -> i64 {
    (k ^ (1u64 << 63)) as i64
}

const DENSE_BLOCK_THRESHOLD: usize = 4224; // 4224 * 2 B == 8448 B (exact breakeven with Dense)
const PENDING_RANK_BLOCKS_BATCH: usize = 512;

struct DenseBlock {
    bits: [u64; 1024],
    prefix: [u16; 128],
}

enum IdBlock {
    Dense(Box<DenseBlock>),
    Sparse(Box<[u16]>),
}

#[inline]
fn build_id_block(los: &[u16]) -> IdBlock {
    if los.len() > DENSE_BLOCK_THRESHOLD {
        let mut blk = Box::new(DenseBlock {
            bits: [0u64; 1024],
            prefix: [0u16; 128],
        });
        for &lo in los {
            blk.bits[(lo >> 6) as usize] |= 1u64 << (lo & 63);
        }
        let mut running = 0u32;
        for g in 0..128 {
            blk.prefix[g] = running as u16;
            for &bw in &blk.bits[(g << 3)..((g + 1) << 3)] {
                running += bw.count_ones();
            }
        }
        IdBlock::Dense(blk)
    } else {
        IdBlock::Sparse(los.into())
    }
}

/// 1-entry register cache for `NodeIdRank::get_cached`: ~90% of consecutive vertices
/// in OSM ways share the same 65,536-ID `hi` block, bypassing `direct_table` DRAM misses.
#[derive(Clone, Copy)]
pub(super) struct NodeIdRankCursor {
    last_hi: u64,
    last_bi: u32,
}

impl NodeIdRankCursor {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            last_hi: u64::MAX,
            last_bi: u32::MAX,
        }
    }
}

struct NodeIdRank {
    block_his: Vec<u64>,
    block_base_nidx: Vec<u64>,
    blocks: Vec<IdBlock>,
    direct_base_hi: u64,
    direct_table: Vec<u32>,
    total: u64,
}

impl NodeIdRank {
    #[inline]
    fn find_block(&self, hi: u64) -> Option<usize> {
        if !self.direct_table.is_empty() && hi >= self.direct_base_hi {
            let off = hi - self.direct_base_hi;
            if off < self.direct_table.len() as u64 {
                let idx = self.direct_table[off as usize];
                return (idx != u32::MAX).then_some(idx as usize);
            }
        }
        self.block_his.binary_search(&hi).ok()
    }

    #[inline]
    fn lookup_in_block(&self, bi: usize, lo: u16) -> Option<u64> {
        let base = self.block_base_nidx[bi];
        match &self.blocks[bi] {
            IdBlock::Sparse(los) => los.binary_search(&lo).ok().map(|p| base + p as u64),
            IdBlock::Dense(blk) => {
                let w = (lo >> 6) as usize;
                let bit = (lo & 63) as u32;
                let word = blk.bits[w];
                if ((word >> bit) & 1) == 0 {
                    return None;
                }
                let g = w >> 3;
                let mut cnt = u32::from(blk.prefix[g]);
                for &bw in &blk.bits[(g << 3)..w] {
                    cnt += bw.count_ones();
                }
                cnt += (word & ((1u64 << bit) - 1)).count_ones();
                Some(base + u64::from(cnt))
            }
        }
    }

    #[inline]
    fn get(&self, id: i64) -> Option<u64> {
        if self.total == 0 {
            return None;
        }
        let k = id_to_u64(id);
        let bi = self.find_block(k >> 16)?;
        self.lookup_in_block(bi, k as u16)
    }

    #[inline]
    fn get_cached(&self, id: i64, cursor: &mut NodeIdRankCursor) -> Option<u64> {
        if self.total == 0 {
            return None;
        }
        let k = id_to_u64(id);
        let hi = k >> 16;
        let bi = if hi == cursor.last_hi {
            if cursor.last_bi == u32::MAX {
                return None;
            }
            cursor.last_bi as usize
        } else {
            match self.find_block(hi) {
                Some(idx) => {
                    cursor.last_hi = hi;
                    cursor.last_bi = idx as u32;
                    idx
                }
                None => {
                    cursor.last_hi = hi;
                    cursor.last_bi = u32::MAX;
                    return None;
                }
            }
        };
        self.lookup_in_block(bi, k as u16)
    }

    #[inline]
    fn select(&self, nidx: u64) -> i64 {
        debug_assert!(nidx < self.total);
        let bi = self.block_base_nidx.partition_point(|&b| b <= nidx) - 1;
        let hi = self.block_his[bi];
        let local = (nidx - self.block_base_nidx[bi]) as u32;
        let lo = match &self.blocks[bi] {
            IdBlock::Sparse(los) => los[local as usize],
            IdBlock::Dense(blk) => {
                let g = blk.prefix.partition_point(|&p| u32::from(p) <= local) - 1;
                let mut rem = local - u32::from(blk.prefix[g]);
                let mut w = g << 3;
                loop {
                    let c = blk.bits[w].count_ones();
                    if rem < c {
                        let mut word = blk.bits[w];
                        for _ in 0..rem {
                            word &= word - 1;
                        }
                        break ((w << 6) as u32 + word.trailing_zeros()) as u16;
                    }
                    rem -= c;
                    w += 1;
                }
            }
        };
        u64_to_id((hi << 16) | u64::from(lo))
    }
}

#[derive(Default)]
struct NodeIdRankBuilder {
    cur_hi: Option<u64>,
    cur_los: Vec<u16>,
    pending_raw: Vec<Vec<u16>>,
    free_los: Vec<Vec<u16>>,
    block_his: Vec<u64>,
    block_base_nidx: Vec<u64>,
    blocks: Vec<IdBlock>,
    total: u64,
}

impl NodeIdRankBuilder {
    #[inline]
    fn push_id(&mut self, id: i64) {
        let k = id_to_u64(id);
        let hi = k >> 16;
        let lo = k as u16;
        if self.cur_hi != Some(hi) {
            self.queue_cur_block();
            self.cur_hi = Some(hi);
        }
        self.cur_los.push(lo);
    }

    fn queue_cur_block(&mut self) {
        let Some(hi) = self.cur_hi.take() else {
            return;
        };
        if self.cur_los.is_empty() {
            return;
        }
        self.block_his.push(hi);
        self.block_base_nidx.push(self.total);
        self.total += self.cur_los.len() as u64;
        let next_buf = self.free_los.pop().unwrap_or_default();
        let filled = std::mem::replace(&mut self.cur_los, next_buf);
        self.pending_raw.push(filled);
        if self.pending_raw.len() >= PENDING_RANK_BLOCKS_BATCH {
            self.flush_pending_blocks();
        }
    }

    fn flush_pending_blocks(&mut self) {
        if self.pending_raw.is_empty() {
            return;
        }
        let built: Vec<IdBlock> = if self.pending_raw.len() < 32 {
            self.pending_raw
                .iter()
                .map(|los| build_id_block(los))
                .collect()
        } else {
            // Keep dense-block conversion on a small bounded thread group (<=4) so we never
            // oversubscribe the 32 PBF decode threads running concurrently during Stage 1.
            let nthreads = worker_count().clamp(1, 4);
            let per = self.pending_raw.len().div_ceil(nthreads).max(1);
            let parts: Vec<Vec<IdBlock>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for ch in self.pending_raw.chunks(per) {
                    handles.push(scope.spawn(move || {
                        ch.iter().map(|los| build_id_block(los)).collect::<Vec<_>>()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            parts.into_iter().flatten().collect()
        };
        self.blocks.extend(built);
        for mut buf in self.pending_raw.drain(..) {
            buf.clear();
            if self.free_los.len() < PENDING_RANK_BLOCKS_BATCH {
                self.free_los.push(buf);
            }
        }
    }

    fn finish(mut self) -> NodeIdRank {
        self.queue_cur_block();
        self.flush_pending_blocks();
        let (direct_base_hi, direct_table) = if !self.block_his.is_empty() {
            let min_hi = self.block_his[0];
            let max_hi = *self.block_his.last().unwrap();
            let span = max_hi.saturating_sub(min_hi);
            if span <= 4_000_000 {
                let mut table = vec![u32::MAX; (span as usize) + 1];
                for (bi, &hi) in self.block_his.iter().enumerate() {
                    table[(hi - min_hi) as usize] = bi as u32;
                }
                (min_hi, table)
            } else {
                (0, Vec::new())
            }
        } else {
            (0, Vec::new())
        };
        NodeIdRank {
            block_his: self.block_his,
            block_base_nidx: self.block_base_nidx,
            blocks: self.blocks,
            direct_base_hi,
            direct_table,
            total: self.total,
        }
    }
}

/// Columnar ID-less chunk encoder: stores `[count: u16][first_x: i32][first_y: i32]`
/// followed by `count - 1` zigzag-varint `dx` deltas and `count - 1` zigzag-varint `dy` deltas.
/// Pairs with `NodeIdRank` to store Planet coordinates compactly without duplicating node IDs.
fn encode_xy_chunk(nodes: &[RawNode], out: &mut Vec<u8>) {
    out.clear();
    if nodes.is_empty() {
        return;
    }
    out.extend_from_slice(&(nodes.len() as u16).to_le_bytes());
    out.extend_from_slice(&nodes[0].x.to_le_bytes());
    out.extend_from_slice(&nodes[0].y.to_le_bytes());
    let mut px = nodes[0].x;
    for &n in &nodes[1..] {
        signed(out, i64::from(n.x) - i64::from(px));
        px = n.x;
    }
    let mut py = nodes[0].y;
    for &n in &nodes[1..] {
        signed(out, i64::from(n.y) - i64::from(py));
        py = n.y;
    }
}

/// Decode a columnar ID-less chunk into `(xs, ys)` slices (returning `count`).
#[inline]
fn decode_xy_chunk(
    bytes: &[u8],
    xs: &mut [i32; CHUNK_NODES],
    ys: &mut [i32; CHUNK_NODES],
) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let mut x = i32::from_le_bytes(bytes[2..6].try_into().unwrap());
    let mut y = i32::from_le_bytes(bytes[6..10].try_into().unwrap());
    xs[0] = x;
    ys[0] = y;
    let mut pos = 10usize;
    for slot in &mut xs[1..count] {
        x = (i64::from(x) + read_svarint(bytes, &mut pos)) as i32;
        *slot = x;
    }
    for slot in &mut ys[1..count] {
        y = (i64::from(y) + read_svarint(bytes, &mut pos)) as i32;
        *slot = y;
    }
    debug_assert_eq!(pos, bytes.len());
    count
}

#[inline]
pub(super) fn hash_xy(x: i32, y: i32) -> u64 {
    let mut v = (u64::from(x as u32) << 32) | u64::from(y as u32);
    v ^= v >> 30;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 27;
    v = v.wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}

/// Fused Stage 1/2 duplicate `(x, y)` Bloom filter: populated in parallel during
/// Stage 1 PBF node decoding so Stage 2 skips its Pass 1 full scan of `CompactNodeStore`.
pub(super) struct XyBloomFilter {
    seen: AtomicBitSet,
    dup: AtomicBitSet,
    mask: u64,
}

impl XyBloomFilter {
    pub(super) fn new(file_len: u64, budget: &MemoryBudget) -> Self {
        // Bound combined `seen + dup` RAM by both `budget / 10` AND `~4 bits / estimated node`
        // (capped at 2 GiB total: 1 GiB `seen` + 1 GiB `dup`).
        let est_nodes = (file_len / 4).max(1024);
        let file_cap = (est_nodes.saturating_mul(4) / 8).clamp(4096, 2 * 1024 * 1024 * 1024);
        let budget_cap = (budget.limit_bytes() / 10).clamp(4096, 2 * 1024 * 1024 * 1024);
        let per_bitset = (file_cap.min(budget_cap) / 2).max(2048);
        let bitset_bytes = 1u64 << per_bitset.ilog2();
        let bitset_bits = bitset_bytes * 8;
        Self {
            seen: AtomicBitSet::new(bitset_bits),
            dup: AtomicBitSet::new(bitset_bits),
            mask: bitset_bits - 1,
        }
    }

    #[inline]
    pub(super) fn observe(&self, x: i32, y: i32) {
        let idx = hash_xy(x, y) & self.mask;
        if self.seen.test_and_set(idx) {
            self.dup.set(idx);
        }
    }

    /// Drop the `seen` bitset immediately and return `(dup1, bitset_mask)` for Stage 2.
    pub(super) fn into_dup(self) -> (AtomicBitSet, u64) {
        (self.dup, self.mask)
    }
}

/// Encode a single 1..=64 node mini-block into `out`.
#[inline]
fn encode_mini_block(mb: &[RawNode], out: &mut Vec<u8>) {
    let len_pos = out.len();
    out.extend_from_slice(&[0u8; 2]);
    let start = out.len();
    out.push(mb.len() as u8);
    let first = mb[0];
    out.extend_from_slice(&first.id.to_le_bytes());
    out.extend_from_slice(&first.x.to_le_bytes());
    out.extend_from_slice(&first.y.to_le_bytes());
    let (mut pid, mut px, mut py) = (first.id, first.x, first.y);
    for &n in &mb[1..] {
        debug_assert!(n.id > pid);
        varint(out, n.id.wrapping_sub(pid) as u64);
        signed(out, i64::from(n.x) - i64::from(px));
        signed(out, i64::from(n.y) - i64::from(py));
        pid = n.id;
        px = n.x;
        py = n.y;
    }
    let payload_len = (out.len() - start) as u16;
    out[len_pos..len_pos + 2].copy_from_slice(&payload_len.to_le_bytes());
}

#[inline]
fn read_uvarint(src: &[u8], pos: &mut usize) -> u64 {
    let b0 = src[*pos];
    *pos += 1;
    if b0 < 0x80 {
        return u64::from(b0);
    }
    let mut val = u64::from(b0 & 0x7f);
    let mut shift = 7u32;
    loop {
        let b = src[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return val;
        }
        shift += 7;
    }
}

#[inline]
fn read_svarint(src: &[u8], pos: &mut usize) -> i64 {
    let v = read_uvarint(src, pos);
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Encode up to `CHUNK_NODES` sorted `RawNode`s into compact delta mini-blocks.
/// Each mini-block is prefixed by its `u16` payload byte length so sparse lookups
/// can skip untouched 64-node mini-blocks without decoding any varints.
fn encode_chunk(nodes: &[RawNode], out: &mut Vec<u8>) {
    out.clear();
    for mb in nodes.chunks(MINI_BLOCK) {
        encode_mini_block(mb, out);
    }
}

/// Decode a mini-block body header at `body` (past the 2-byte `payload_len`):
/// returns `(count, first_id, first_x, first_y, delta_pos)`.
#[inline]
fn read_mini_block_header(bytes: &[u8], body: usize) -> (usize, i64, i32, i32, usize) {
    let count = bytes[body] as usize;
    let p = body + 1;
    let id = i64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
    let x = i32::from_le_bytes(bytes[p + 8..p + 12].try_into().unwrap());
    let y = i32::from_le_bytes(bytes[p + 12..p + 16].try_into().unwrap());
    (count, id, x, y, p + 16)
}

/// Decode one compressed chunk of `RawNode`s into `dst`.
fn decode_chunk(bytes: &[u8], dst: &mut Vec<RawNode>) {
    dst.clear();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let payload_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        let body = pos + 2;
        let mb_end = body + payload_len;
        let (count, mut id, mut x, mut y, mut p) = read_mini_block_header(bytes, body);
        dst.push(RawNode { id, x, y });
        for _ in 1..count {
            id = id.wrapping_add(read_uvarint(bytes, &mut p) as i64);
            x = (i64::from(x) + read_svarint(bytes, &mut p)) as i32;
            y = (i64::from(y) + read_svarint(bytes, &mut p)) as i32;
            dst.push(RawNode { id, x, y });
        }
        debug_assert_eq!(p, mb_end);
        pos = mb_end;
    }
}

/// Packed 12-byte `(node_id, slot)` request (25% smaller than `(i64, u32)` which pads to 16 B).
#[derive(Clone, Copy)]
pub(super) struct WayReq {
    nid_lo: u32,
    nid_hi: i32,
    pub slot: u32,
}

impl WayReq {
    #[inline]
    pub(super) fn new(nid: i64, slot: u32) -> Self {
        Self {
            nid_lo: nid as u32,
            nid_hi: (nid >> 32) as i32,
            slot,
        }
    }

    #[inline]
    pub(super) fn nid(self) -> i64 {
        (i64::from(self.nid_hi) << 32) | i64::from(self.nid_lo)
    }
}

/// Resolve a sorted slice of `(node_id, payload)` requests falling inside one
/// mini-block chunk, decoding ONLY touched 64-node mini-blocks with early exit.
fn resolve_sorted_reqs_in_chunk<R: Copy>(
    bytes: &[u8],
    base_nidx: u64,
    reqs: &[R],
    req_kv: impl Fn(R) -> (i64, u32),
    mut on_match: impl FnMut(u32, u64, RawNode) -> Result<()>,
) -> Result<()> {
    if reqs.is_empty() || bytes.is_empty() {
        return Ok(());
    }
    let max_req = req_kv(reqs[reqs.len() - 1]).0;
    let mut mb_first_id = [0i64; 64];
    let mut mb_pos = [0usize; 64];
    let mut mb_nidx = [0u64; 64];
    let mut num_mbs = 0usize;
    let mut pos = 0usize;
    let mut running_nidx = base_nidx;
    while pos < bytes.len() {
        let payload_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        let body = pos + 2;
        let count = bytes[body] as u64;
        let first_id = i64::from_le_bytes(bytes[body + 1..body + 9].try_into().unwrap());
        if first_id > max_req {
            break;
        }
        mb_first_id[num_mbs] = first_id;
        mb_pos[num_mbs] = body;
        mb_nidx[num_mbs] = running_nidx;
        num_mbs += 1;
        running_nidx += count;
        pos = body + payload_len;
    }

    let mut ri = 0usize;
    let mut cur_mb = 0usize;
    while ri < reqs.len() && cur_mb < num_mbs {
        let req_id = req_kv(reqs[ri]).0;
        if req_id < mb_first_id[cur_mb] {
            ri += 1;
            continue;
        }
        while cur_mb + 1 < num_mbs && mb_first_id[cur_mb + 1] <= req_id {
            cur_mb += 1;
        }
        let next_mb_first = if cur_mb + 1 < num_mbs {
            mb_first_id[cur_mb + 1]
        } else {
            i64::MAX
        };
        let mut mb_end = ri + 1;
        while mb_end < reqs.len() && req_kv(reqs[mb_end]).0 < next_mb_first {
            mb_end += 1;
        }
        let (count, mut id, mut x, mut y, mut p) = read_mini_block_header(bytes, mb_pos[cur_mb]);
        let mb_base = mb_nidx[cur_mb];
        while ri < mb_end && req_kv(reqs[ri]).0 < id {
            ri += 1;
        }
        while ri < mb_end && req_kv(reqs[ri]).0 == id {
            on_match(req_kv(reqs[ri]).1, mb_base, RawNode { id, x, y })?;
            ri += 1;
        }
        for k in 1..count {
            if ri >= mb_end {
                break;
            }
            id = id.wrapping_add(read_uvarint(bytes, &mut p) as i64);
            x = (i64::from(x) + read_svarint(bytes, &mut p)) as i32;
            y = (i64::from(y) + read_svarint(bytes, &mut p)) as i32;
            while ri < mb_end && req_kv(reqs[ri]).0 < id {
                ri += 1;
            }
            while ri < mb_end && req_kv(reqs[ri]).0 == id {
                on_match(req_kv(reqs[ri]).1, mb_base + k as u64, RawNode { id, x, y })?;
                ri += 1;
            }
        }
        ri = mb_end;
        cur_mb += 1;
    }
    Ok(())
}

/// Compact 1-bit-per-node atomic bitset supporting >4 billion nodes (`u64` indices).
pub(super) struct AtomicBitSet {
    words: Vec<AtomicU64>,
    len: u64,
}

impl AtomicBitSet {
    pub(super) fn new(len: u64) -> Self {
        let nwords = len.div_ceil(64) as usize;
        let words = (0..nwords).map(|_| AtomicU64::new(0)).collect();
        Self { words, len }
    }

    pub(super) fn from_words(mut raw_words: Vec<u64>, len: u64) -> Self {
        let nwords = len.div_ceil(64) as usize;
        raw_words.resize(nwords, 0);
        let words = raw_words.into_iter().map(AtomicU64::new).collect();
        Self { words, len }
    }

    pub(super) fn or_from(&self, other: &Self) {
        debug_assert_eq!(self.words.len(), other.words.len());
        for (dst, src) in self.words.iter().zip(other.words.iter()) {
            let v = src.load(Ordering::Relaxed);
            if v != 0 {
                dst.fetch_or(v, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(super) fn set(&self, idx: u64) {
        debug_assert!(idx < self.len);
        let w = (idx >> 6) as usize;
        let mask = 1u64 << (idx & 63);
        if (self.words[w].load(Ordering::Relaxed) & mask) == 0 {
            self.words[w].fetch_or(mask, Ordering::Relaxed);
        }
    }

    /// Atomically sets bit `idx` and returns `true` if the bit was ALREADY set.
    #[inline]
    pub(super) fn test_and_set(&self, idx: u64) -> bool {
        debug_assert!(idx < self.len);
        let w = (idx >> 6) as usize;
        let mask = 1u64 << (idx & 63);
        if (self.words[w].load(Ordering::Relaxed) & mask) != 0 {
            return true;
        }
        (self.words[w].fetch_or(mask, Ordering::Relaxed) & mask) != 0
    }

    pub(super) fn count_ones(&self) -> u64 {
        self.words
            .iter()
            .map(|w| u64::from(w.load(Ordering::Relaxed).count_ones()))
            .sum()
    }

    #[inline]
    pub(super) fn get(&self, idx: u64) -> bool {
        debug_assert!(idx < self.len);
        let w = (idx >> 6) as usize;
        ((self.words[w].load(Ordering::Relaxed) >> (idx & 63)) & 1) != 0
    }

    #[inline]
    pub(super) fn word(&self, w: usize) -> u64 {
        self.words[w].load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn num_words(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub(super) fn len(&self) -> u64 {
        self.len
    }
}

/// Build a compact O(1) `BitRank` mapping `u64` node index (>4B supported) to
/// dense `u32` surviving node feature index (`is_feature || !used_by_way`).
pub(super) fn build_node_rank(
    is_feature: &AtomicBitSet,
    used_by_way: &AtomicBitSet,
) -> Result<BitRank> {
    let len = is_feature.len();
    let nwords = is_feature.num_words();
    let mut words = Vec::with_capacity(nwords);
    for w in 0..nwords {
        let mut bits = is_feature.word(w) | !used_by_way.word(w);
        if w + 1 == nwords {
            let rem = (len & 63) as u32;
            if rem != 0 {
                bits &= (1u64 << rem) - 1;
            }
        }
        words.push(bits);
    }
    BitRank::from_words(words)
}

enum ShardData {
    Ram(Vec<u8>),
    Disk { file: File, len: u64 },
}

impl ShardData {
    #[inline]
    fn is_in_memory(&self) -> bool {
        matches!(self, Self::Ram(_))
    }

    #[inline]
    fn len(&self) -> u64 {
        match self {
            Self::Ram(v) => v.len() as u64,
            Self::Disk { len, .. } => *len,
        }
    }

    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Ram(v) => Some(v.as_slice()),
            Self::Disk { .. } => None,
        }
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        match self {
            Self::Ram(v) => {
                let s = offset as usize;
                dst.copy_from_slice(&v[s..s + dst.len()]);
                Ok(())
            }
            Self::Disk { file, .. } => read_file_exact_at(file, offset, dst),
        }
    }

    fn read_all_into(&self, dst: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Ram(v) => {
                dst.clear();
                dst.extend_from_slice(v);
                Ok(())
            }
            Self::Disk { file, len } => {
                if *len == 0 {
                    dst.clear();
                    return Ok(());
                }
                let total = usize::try_from(*len)
                    .map_err(|_| anyhow::anyhow!("compact node shard length exceeds usize"))?;
                read_file_all_fast(file, total, dst)?;
                Ok(())
            }
        }
    }

    fn advise_dontneed(&self) {
        if let Self::Disk { file, len } = self {
            advise_dontneed(file, 0, *len);
        }
    }
}

struct CompactNodeShard {
    name: String,
    data: ShardData,
    mem_bytes: u64,
    start_chunk: usize,
    end_chunk: usize,
}

impl CompactNodeShard {
    fn release(self, budget: &MemoryBudget) {
        self.data.advise_dontneed();
        drop(self.data);
        if self.mem_bytes > 0 {
            budget.release_ram(self.mem_bytes);
        } else {
            budget.remove_file(&self.name);
        }
    }
}

enum CompactShardWriter {
    Ram {
        name: String,
        buf: Vec<u8>,
        reserved: u64,
        start_chunk: usize,
    },
    Disk {
        name: String,
        writer: BlobWriter,
        written: u64,
        start_chunk: usize,
    },
}

impl CompactShardWriter {
    fn create(name: String, start_chunk: usize, budget: &MemoryBudget) -> Result<Self> {
        let initial = 1024 * 1024u64;
        if budget.try_reserve_ram(initial) {
            Ok(Self::Ram {
                name,
                buf: Vec::with_capacity(initial as usize),
                reserved: initial,
                start_chunk,
            })
        } else {
            let writer = BlobWriter::new(budget.create_file(&name)?);
            Ok(Self::Disk {
                name,
                writer,
                written: 0,
                start_chunk,
            })
        }
    }

    fn append(&mut self, data: &[u8], budget: &MemoryBudget) -> Result<(u64, u64)> {
        if let Self::Ram {
            name,
            buf,
            reserved,
            start_chunk,
        } = self
        {
            let needed = (buf.len() + data.len()) as u64;
            if needed <= *reserved {
                let start = buf.len() as u64;
                buf.extend_from_slice(data);
                return Ok((start, buf.len() as u64));
            }
            let exact_grow = needed - *reserved;
            let batch_grow = exact_grow.max(1024 * 1024);
            if budget.try_reserve_ram(batch_grow) {
                *reserved += batch_grow;
                let start = buf.len() as u64;
                buf.extend_from_slice(data);
                return Ok((start, buf.len() as u64));
            }
            if batch_grow != exact_grow && budget.try_reserve_ram(exact_grow) {
                *reserved += exact_grow;
                let start = buf.len() as u64;
                buf.extend_from_slice(data);
                return Ok((start, buf.len() as u64));
            }
            // RAM spill pool full: flush buffered shard cleanly to disk before
            // mutating `self` so an I/O error leaves `Self::Ram` intact for cleanup.
            let mut writer = BlobWriter::new(budget.create_file(name.as_str())?);
            let old_len = buf.len() as u64;
            if !buf.is_empty()
                && let Err(err) = writer.append(buf.as_slice())
            {
                drop(writer);
                budget.remove_file(name.as_str());
                return Err(err);
            }
            let name_owned = std::mem::take(name);
            let old_reserved = std::mem::take(reserved);
            *buf = Vec::new();
            let sc = *start_chunk;
            budget.release_ram(old_reserved);
            *self = Self::Disk {
                name: name_owned,
                writer,
                written: old_len,
                start_chunk: sc,
            };
        }
        if let Self::Disk {
            writer, written, ..
        } = self
        {
            let start = writer.append(data)?;
            *written += data.len() as u64;
            return Ok((start, *written));
        }
        unreachable!()
    }

    fn discard(self, budget: &MemoryBudget) {
        match self {
            Self::Ram { reserved, .. } => {
                if reserved > 0 {
                    budget.release_ram(reserved);
                }
            }
            Self::Disk { name, writer, .. } => {
                drop(writer);
                budget.remove_file(&name);
            }
        }
    }

    fn finish(self, end_chunk: usize, budget: &MemoryBudget) -> Result<CompactNodeShard> {
        match self {
            Self::Ram {
                name,
                buf,
                reserved,
                start_chunk,
            } => {
                let len = buf.len() as u64;
                if reserved > len {
                    budget.release_ram(reserved - len);
                }
                Ok(CompactNodeShard {
                    name,
                    data: ShardData::Ram(buf),
                    mem_bytes: len,
                    start_chunk,
                    end_chunk,
                })
            }
            Self::Disk {
                name,
                writer,
                start_chunk,
                ..
            } => {
                let (file, len) = writer.into_file()?;
                advise_dontneed(&file, 0, len);
                Ok(CompactNodeShard {
                    name,
                    data: ShardData::Disk { file, len },
                    mem_bytes: 0,
                    start_chunk,
                    end_chunk,
                })
            }
        }
    }
}

/// Sequence-ordered builder for a sharded `CompactNodeStore`.
///
/// When PBF node blocks arrive in strictly ascending node-ID order (99.9% of
/// real PBFs), writes rolling `nodes_compact_p{s}.spill` shards (RAM-first with
/// automatic disk overflow) directly in 4,096-node delta chunks so each shard can
/// be dropped and reclaimed progressively during Stage 5a. If any out-of-order block
/// is observed, seamlessly falls back to external k-way merge sorting on `finish()`.
const ENCODE_BATCH_CHUNKS: usize = 64;

pub(super) struct CompactNodeBuilder {
    next_seq: usize,
    pending: BTreeMap<usize, (bool, Vec<RawNode>)>,
    globally_sorted: bool,
    prev_max_id: i64,
    total_nodes: u64,
    use_id_rank: bool,
    id_rank_builder: NodeIdRankBuilder,
    // Sorted fast path state (sharded, batching full 4,096-node chunks for parallel delta encoding):
    compact_writer: Option<CompactShardWriter>,
    finished_shards: Vec<CompactNodeShard>,
    cur_shard_nodes: u64,
    chunk_buf: Vec<RawNode>,
    ready_chunks: Vec<Vec<RawNode>>,
    free_chunks: Vec<Vec<RawNode>>,
    enc_pool: Vec<Vec<u8>>,
    chunk_first_ids: Vec<i64>,
    chunk_shard: Vec<u16>,
    chunk_offsets: Vec<u64>,
    chunk_lens: Vec<u32>,
    // Unsorted fallback state (only created if an out-of-order node appears):
    raw_writer: Option<BlobWriter>,
}

impl CompactNodeBuilder {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::new_with_id_rank(true)
    }

    /// Construct a builder sized for an input PBF of `file_len` bytes under `budget`,
    /// enabling the hybrid Roaring-style `NodeIdRank` whenever it fits comfortably
    /// within half the memory budget.
    pub(super) fn for_file(file_len: u64, budget: &MemoryBudget) -> Self {
        let est_nodes = (file_len / 8).max(1024);
        let est_id_rank_bytes = est_nodes.saturating_mul(2).min(2 * 1024 * 1024 * 1024);
        let use_id_rank = budget.limit_bytes() >= est_id_rank_bytes.saturating_mul(2);
        Self::new_with_id_rank(use_id_rank)
    }

    pub(super) fn new_with_id_rank(use_id_rank: bool) -> Self {
        Self {
            next_seq: 0,
            pending: BTreeMap::new(),
            globally_sorted: true,
            prev_max_id: i64::MIN,
            total_nodes: 0,
            use_id_rank,
            id_rank_builder: NodeIdRankBuilder::default(),
            compact_writer: None,
            finished_shards: Vec::new(),
            cur_shard_nodes: 0,
            chunk_buf: Vec::with_capacity(CHUNK_NODES),
            ready_chunks: Vec::with_capacity(ENCODE_BATCH_CHUNKS),
            free_chunks: Vec::with_capacity(ENCODE_BATCH_CHUNKS),
            enc_pool: Vec::with_capacity(ENCODE_BATCH_CHUNKS),
            chunk_first_ids: Vec::new(),
            chunk_shard: Vec::new(),
            chunk_offsets: Vec::new(),
            chunk_lens: Vec::new(),
            raw_writer: None,
        }
    }

    #[inline]
    pub(super) fn total_nodes(&self) -> u64 {
        self.total_nodes
    }

    #[inline]
    pub(super) fn is_globally_sorted(&self) -> bool {
        self.globally_sorted
    }

    #[inline]
    pub(super) fn next_seq(&self) -> usize {
        self.next_seq
    }

    pub(super) fn discard(mut self, budget: &MemoryBudget) {
        if let Some(w) = self.compact_writer.take() {
            w.discard(budget);
        }
        for shard in self.finished_shards.drain(..) {
            shard.release(budget);
        }
        if let Some(rw) = self.raw_writer.take() {
            drop(rw);
            budget.remove_file(UNSORTED_NODES_FILE);
        }
    }

    pub(super) fn push_seq(
        &mut self,
        seq: usize,
        sorted: bool,
        nodes: Vec<RawNode>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.pending.insert(seq, (sorted, nodes));
        self.drain_ready(budget)
    }

    fn apply_block(
        &mut self,
        sorted: bool,
        nodes: Vec<RawNode>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        if self.globally_sorted && (!sorted || nodes[0].id <= self.prev_max_id) {
            self.switch_to_unsorted(budget)?;
        }
        if self.globally_sorted {
            self.prev_max_id = nodes[nodes.len() - 1].id;
            self.append_sorted_nodes(&nodes, budget)
        } else {
            self.append_raw_nodes(&nodes, budget)
        }
    }

    fn drain_ready(&mut self, budget: &MemoryBudget) -> Result<()> {
        while let Some((sorted, nodes)) = self.pending.remove(&self.next_seq) {
            self.next_seq += 1;
            self.apply_block(sorted, nodes, budget)?;
        }
        Ok(())
    }

    fn append_sorted_nodes(&mut self, nodes: &[RawNode], budget: &MemoryBudget) -> Result<()> {
        if self.use_id_rank {
            for n in nodes {
                self.id_rank_builder.push_id(n.id);
            }
        }
        let mut rest = nodes;
        while !rest.is_empty() {
            let space = CHUNK_NODES - self.chunk_buf.len();
            let take = rest.len().min(space);
            self.chunk_buf.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.chunk_buf.len() == CHUNK_NODES {
                let next_buf = self
                    .free_chunks
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(CHUNK_NODES));
                let full = std::mem::replace(&mut self.chunk_buf, next_buf);
                self.ready_chunks.push(full);
                if self.ready_chunks.len() >= ENCODE_BATCH_CHUNKS {
                    self.flush_ready_chunks(budget)?;
                }
            }
        }
        self.total_nodes += nodes.len() as u64;
        Ok(())
    }

    /// Delta-encode & compress all buffered full chunks in parallel across worker threads,
    /// then append them sequentially into rolling `nodes_compact_p*.spill` shards.
    fn flush_ready_chunks(&mut self, budget: &MemoryBudget) -> Result<()> {
        let n = self.ready_chunks.len();
        if n == 0 {
            return Ok(());
        }
        while self.enc_pool.len() < n {
            self.enc_pool.push(Vec::with_capacity(CHUNK_NODES * 8));
        }
        let id_less = self.use_id_rank;
        let encode_one = |ch: &[RawNode], slot: &mut Vec<u8>| {
            if id_less {
                encode_xy_chunk(ch, slot);
            } else {
                encode_chunk(ch, slot);
            }
        };

        let workers = budget.max_workers(worker_count().min(16));
        if workers <= 1 || n < 4 {
            for (ch, slot) in self.ready_chunks.iter().zip(self.enc_pool.iter_mut()) {
                encode_one(ch, slot);
            }
        } else {
            let per = n.div_ceil(workers).max(1);
            std::thread::scope(|scope| {
                for (rch, ech) in self
                    .ready_chunks
                    .chunks(per)
                    .zip(self.enc_pool[..n].chunks_mut(per))
                {
                    scope.spawn(move || {
                        for (ch, slot) in rch.iter().zip(ech.iter_mut()) {
                            encode_one(ch, slot);
                        }
                    });
                }
            });
        }

        let target = budget.part_target_bytes();
        for i in 0..n {
            let shard_idx = self.finished_shards.len();
            ensure!(
                shard_idx <= usize::from(u16::MAX),
                "compact node store exceeds 65,536 shards"
            );
            if self.compact_writer.is_none() {
                let name = format!("nodes_compact_p{shard_idx}.spill");
                self.compact_writer = Some(CompactShardWriter::create(
                    name,
                    self.chunk_first_ids.len(),
                    budget,
                )?);
                self.cur_shard_nodes = 0;
            }
            let first_id = self.ready_chunks[i][0].id;
            let ch_nodes = self.ready_chunks[i].len() as u64;
            let enc = &self.enc_pool[i];
            let enc_len = enc.len() as u32;
            let (start, cur_bytes) = self.compact_writer.as_mut().unwrap().append(enc, budget)?;
            self.cur_shard_nodes += ch_nodes;
            let rolled = cur_bytes >= target || self.cur_shard_nodes >= MAX_NODES_PER_SHARD;
            self.chunk_first_ids.push(first_id);
            self.chunk_shard.push(shard_idx as u16);
            self.chunk_offsets.push(start);
            self.chunk_lens.push(enc_len);
            if rolled {
                let w = self.compact_writer.take().unwrap();
                self.finished_shards
                    .push(w.finish(self.chunk_first_ids.len(), budget)?);
                self.cur_shard_nodes = 0;
            }
        }
        for mut ch in self.ready_chunks.drain(..) {
            ch.clear();
            self.free_chunks.push(ch);
        }
        Ok(())
    }

    fn flush_partial_tail(&mut self, budget: &MemoryBudget) -> Result<()> {
        if !self.chunk_buf.is_empty() {
            let tail = std::mem::take(&mut self.chunk_buf);
            self.ready_chunks.push(tail);
        }
        self.flush_ready_chunks(budget)
    }

    fn switch_to_unsorted(&mut self, budget: &MemoryBudget) -> Result<()> {
        self.globally_sorted = false;
        let mut raw_w = BlobWriter::new(budget.create_file(UNSORTED_NODES_FILE)?);
        // Finalize any active compact shard into `finished_shards` first.
        if let Some(w) = self.compact_writer.take() {
            self.finished_shards
                .push(w.finish(self.chunk_first_ids.len(), budget)?);
        }
        // Decode all already-written compact shards into the raw unsorted file and delete them.
        let partial_rank = if self.use_id_rank {
            Some(std::mem::take(&mut self.id_rank_builder).finish())
        } else {
            None
        };
        let mut cbytes = Vec::new();
        let mut decoded = Vec::with_capacity(CHUNK_NODES);
        let mut xs = [0i32; CHUNK_NODES];
        let mut ys = [0i32; CHUNK_NODES];
        for shard in self.finished_shards.drain(..) {
            for ci in shard.start_chunk..shard.end_chunk {
                let start = self.chunk_offsets[ci];
                let len = self.chunk_lens[ci] as usize;
                let payload: &[u8] = if let Some(slice) = shard.data.as_slice() {
                    &slice[start as usize..start as usize + len]
                } else {
                    cbytes.resize(len, 0);
                    shard.data.read_exact_at(start, &mut cbytes)?;
                    cbytes.as_slice()
                };
                decoded.clear();
                if let Some(ref rank) = partial_rank {
                    let count = decode_xy_chunk(payload, &mut xs, &mut ys);
                    let base = (ci as u64) * (CHUNK_NODES as u64);
                    for k in 0..count {
                        decoded.push(RawNode {
                            id: rank.select(base + k as u64),
                            x: xs[k],
                            y: ys[k],
                        });
                    }
                } else {
                    decode_chunk(payload, &mut decoded);
                }
                write_raw_nodes(&mut raw_w, &decoded)?;
            }
            shard.release(budget);
        }
        drop(partial_rank);
        for ch in self.ready_chunks.drain(..) {
            write_raw_nodes(&mut raw_w, &ch)?;
        }
        write_raw_nodes(&mut raw_w, &self.chunk_buf)?;
        self.chunk_buf.clear();
        self.free_chunks.clear();
        self.cur_shard_nodes = 0;
        self.chunk_first_ids.clear();
        self.chunk_shard.clear();
        self.chunk_offsets.clear();
        self.chunk_lens.clear();
        self.raw_writer = Some(raw_w);
        Ok(())
    }

    fn append_raw_nodes(&mut self, nodes: &[RawNode], budget: &MemoryBudget) -> Result<()> {
        if self.raw_writer.is_none() {
            self.raw_writer = Some(BlobWriter::new(budget.create_file(UNSORTED_NODES_FILE)?));
        }
        write_raw_nodes(self.raw_writer.as_mut().unwrap(), nodes)?;
        self.total_nodes += nodes.len() as u64;
        Ok(())
    }

    pub(super) fn finish(mut self, budget: &MemoryBudget) -> Result<CompactNodeStore> {
        let rest: Vec<_> = std::mem::take(&mut self.pending).into_iter().collect();
        for (_, (sorted, nodes)) in rest {
            self.apply_block(sorted, nodes, budget)?;
        }

        if self.total_nodes == 0 {
            return Ok(CompactNodeStore {
                shards: Vec::new(),
                shard_end_nidx: Vec::new(),
                id_rank: None,
                len: 0,
                spatial_samples: FxHashMap::default(),
                chunk_first_ids: Vec::new(),
                chunk_shard: Vec::new(),
                chunk_offsets: Vec::new(),
                chunk_lens: Vec::new(),
            });
        }

        if !self.globally_sorted {
            // Unsorted fallback: external k-way merge sort feeding merged batches
            // back through `append_sorted_nodes` so parallel chunk encoding,
            // shard rolling, and `NodeIdRank` construction are shared verbatim.
            let expected_total = self.total_nodes;
            let (raw_file, _) = self.raw_writer.take().unwrap().into_file()?;
            let run_cap = (budget.sort_buffer_bytes() / RawNode::SIZE).max(4096);
            let mut sort_buf: Vec<RawNode> =
                Vec::with_capacity(run_cap.min(expected_total as usize));
            let mut run_names: Vec<String> = Vec::new();
            let mut run_files: Vec<File> = Vec::new();
            let mut run_rem: Vec<u64> = Vec::new();

            let flush_run = |buf: &mut Vec<RawNode>,
                             run_names: &mut Vec<String>,
                             run_files: &mut Vec<File>,
                             run_rem: &mut Vec<u64>|
             -> Result<()> {
                if buf.is_empty() {
                    return Ok(());
                }
                buf.sort_unstable_by_key(|n| n.id);
                let name = format!("cnode_run_{}.spill", run_files.len());
                let mut w = BlobWriter::new(budget.create_file(&name)?);
                write_raw_nodes(&mut w, buf)?;
                let (f, _) = w.into_file()?;
                run_names.push(name);
                run_files.push(f);
                run_rem.push(buf.len() as u64);
                buf.clear();
                Ok(())
            };

            let mut rdr = sequential_reader(raw_file)?;
            let mut rbuf = vec![0u8; RawNode::SIZE * 8192];
            let mut rem = expected_total;
            while rem > 0 {
                let take = (rem.min(8192)) as usize;
                let slice = &mut rbuf[..take * RawNode::SIZE];
                rdr.read_exact(slice)?;
                for rec in slice.as_chunks::<{ RawNode::SIZE }>().0 {
                    sort_buf.push(RawNode::decode(rec));
                    if sort_buf.len() >= run_cap {
                        flush_run(&mut sort_buf, &mut run_names, &mut run_files, &mut run_rem)?;
                    }
                }
                rem -= take as u64;
            }
            flush_run(&mut sort_buf, &mut run_names, &mut run_files, &mut run_rem)?;
            drop(rdr);
            drop(sort_buf);
            drop(rbuf);
            budget.remove_file(UNSORTED_NODES_FILE);

            let mut readers: Vec<std::io::BufReader<File>> = run_files
                .into_iter()
                .map(sequential_reader)
                .collect::<Result<_>>()?;
            let mut heads: Vec<Option<RawNode>> = vec![None; readers.len()];
            let mut heap: BinaryHeap<Reverse<(i64, usize)>> =
                BinaryHeap::with_capacity(readers.len());
            let mut rec_buf = [0u8; RawNode::SIZE];
            for (ri, r) in readers.iter_mut().enumerate() {
                if run_rem[ri] > 0 {
                    r.read_exact(&mut rec_buf)?;
                    run_rem[ri] -= 1;
                    let n = RawNode::decode(&rec_buf);
                    heads[ri] = Some(n);
                    heap.push(Reverse((n.id, ri)));
                }
            }

            self.total_nodes = 0;
            let mut batch = Vec::with_capacity(CHUNK_NODES);
            let mut prev_id = None;
            while let Some(Reverse((_, ri))) = heap.pop() {
                let node = heads[ri].take().unwrap();
                if let Some(prev) = prev_id {
                    ensure!(node.id != prev, "duplicate OSM node ID {}", node.id);
                }
                prev_id = Some(node.id);
                batch.push(node);
                if batch.len() == CHUNK_NODES {
                    self.append_sorted_nodes(&batch, budget)?;
                    batch.clear();
                }
                if run_rem[ri] > 0 {
                    readers[ri].read_exact(&mut rec_buf)?;
                    run_rem[ri] -= 1;
                    let next = RawNode::decode(&rec_buf);
                    heads[ri] = Some(next);
                    heap.push(Reverse((next.id, ri)));
                }
            }
            if !batch.is_empty() {
                self.append_sorted_nodes(&batch, budget)?;
            }
            drop(readers);
            for name in run_names {
                budget.remove_file(&name);
            }
            ensure!(
                self.total_nodes == expected_total,
                "unsorted node merge count mismatch: got {}, expected {}",
                self.total_nodes,
                expected_total
            );
        }

        self.flush_partial_tail(budget)?;
        if let Some(w) = self.compact_writer.take() {
            self.finished_shards
                .push(w.finish(self.chunk_first_ids.len(), budget)?);
        }
        let id_rank = if self.use_id_rank {
            Some(self.id_rank_builder.finish())
        } else {
            None
        };
        let shard_end_nidx: Vec<u64> = self
            .finished_shards
            .iter()
            .map(|s| ((s.end_chunk as u64) * (CHUNK_NODES as u64)).min(self.total_nodes))
            .collect();
        Ok(CompactNodeStore {
            shards: self.finished_shards.into_iter().map(Some).collect(),
            shard_end_nidx,
            id_rank,
            len: self.total_nodes,
            spatial_samples: FxHashMap::default(),
            chunk_first_ids: self.chunk_first_ids,
            chunk_shard: self.chunk_shard,
            chunk_offsets: self.chunk_offsets,
            chunk_lens: self.chunk_lens,
        })
    }
}

/// Sharded, compact delta-encoded sorted node store (optionally ID-less columnar
/// when `id_rank` is present). Shards can be dropped and deleted progressively
/// during Stage 5a to flatten peak disk.
pub(super) struct CompactNodeStore {
    shards: Vec<Option<CompactNodeShard>>,
    shard_end_nidx: Vec<u64>,
    id_rank: Option<NodeIdRank>,
    pub len: u64,
    pub spatial_samples: FxHashMap<u32, u64>,
    pub chunk_first_ids: Vec<i64>,
    chunk_shard: Vec<u16>,
    chunk_offsets: Vec<u64>,
    chunk_lens: Vec<u32>,
}

impl CompactNodeStore {
    pub(super) fn merge_spatial_samples(&mut self, samples: FxHashMap<u32, u64>) {
        for (k, v) in samples {
            *self.spatial_samples.entry(k).or_insert(0) += v;
        }
    }

    #[inline]
    pub(super) fn num_chunks(&self) -> usize {
        self.chunk_first_ids.len()
    }

    #[inline]
    pub(super) fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub(super) fn has_id_rank(&self) -> bool {
        self.id_rank.is_some()
    }

    #[inline]
    pub(super) fn lookup_nidx(&self, nid: i64) -> Option<u64> {
        self.id_rank.as_ref()?.get(nid)
    }

    #[inline]
    pub(super) fn lookup_nidx_cached(
        &self,
        nid: i64,
        cursor: &mut NodeIdRankCursor,
    ) -> Option<u64> {
        self.id_rank.as_ref()?.get_cached(nid, cursor)
    }

    #[inline]
    pub(super) fn shard_start_nidx(&self, shard_idx: usize) -> u64 {
        let s = self.shards[shard_idx]
            .as_ref()
            .expect("shard already dropped");
        (s.start_chunk as u64) * (CHUNK_NODES as u64)
    }

    #[inline]
    pub(super) fn shard_of_nidx(&self, nidx: u64) -> usize {
        self.shard_end_nidx.partition_point(|&end| end <= nidx)
    }

    #[inline]
    fn chunk_meta(&self, ci: usize) -> (u64, usize) {
        (self.chunk_offsets[ci], self.chunk_lens[ci] as usize)
    }

    #[inline]
    pub(super) fn shard_chunk_range(&self, shard_idx: usize) -> (usize, usize) {
        let s = self.shards[shard_idx]
            .as_ref()
            .expect("shard already dropped");
        (s.start_chunk, s.end_chunk)
    }

    /// Total byte length of all active shards (RAM + disk).
    pub(super) fn total_bytes(&self) -> u64 {
        self.shards.iter().flatten().map(|s| s.data.len()).sum()
    }

    /// Total byte length of all active disk-backed shards (0 when all shards fit in RAM).
    pub(super) fn disk_bytes(&self) -> u64 {
        self.shards
            .iter()
            .flatten()
            .filter(|s| !s.data.is_in_memory())
            .map(|s| s.data.len())
            .sum()
    }

    #[inline]
    pub(super) fn is_shard_in_memory(&self, shard_idx: usize) -> bool {
        self.shards[shard_idx]
            .as_ref()
            .is_some_and(|s| s.data.is_in_memory())
    }

    #[inline]
    pub(super) fn shard_as_slice(&self, shard_idx: usize) -> Option<&[u8]> {
        self.shards[shard_idx]
            .as_ref()
            .and_then(|s| s.data.as_slice())
    }

    /// Sequentially stream shard `shard_idx` into `dst` (4-way parallel `pread` on disk).
    pub(super) fn read_shard_bytes(&self, shard_idx: usize, dst: &mut Vec<u8>) -> Result<()> {
        let s = self.shards[shard_idx]
            .as_ref()
            .expect("shard already dropped");
        s.data.read_all_into(dst)
    }

    /// Shared 2 MiB batched sequential window reader across `[start_ci..end_ci)`.
    /// Evaluates `keep(ci)` once per chunk, skips false chunks, and trims trailing
    /// skipped chunks from each disk read.
    fn visit_chunk_range_raw(
        &self,
        start_ci: usize,
        end_ci: usize,
        mut keep: impl FnMut(usize) -> bool,
        mut on_chunk: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        const READ_WINDOW: u64 = 2 * 1024 * 1024;
        let end = end_ci.min(self.chunk_first_ids.len());
        let mut raw_buf = Vec::new();
        let mut kept: Vec<bool> = Vec::new();
        let mut ci = start_ci;
        while ci < end {
            if !keep(ci) {
                ci += 1;
                continue;
            }
            let sidx = usize::from(self.chunk_shard[ci]);
            let data = self.data_for_chunk(ci);
            if let Some(bytes) = data.as_slice() {
                let mut first = true;
                while ci < end && usize::from(self.chunk_shard[ci]) == sidx {
                    let want = if first {
                        first = false;
                        true
                    } else {
                        keep(ci)
                    };
                    if want {
                        let (start, len) = self.chunk_meta(ci);
                        on_chunk(ci, &bytes[start as usize..start as usize + len])?;
                    }
                    ci += 1;
                }
                continue;
            }
            let (win_start_off, first_len) = self.chunk_meta(ci);
            kept.clear();
            kept.push(true);
            let mut cj = ci + 1;
            let mut win_end_off = win_start_off + first_len as u64;
            let mut last_kept_end = cj;
            while cj < end && usize::from(self.chunk_shard[cj]) == sidx {
                let (next_off, next_len) = self.chunk_meta(cj);
                let next_end = next_off + next_len as u64;
                if next_off < win_end_off || (next_end - win_start_off) > READ_WINDOW {
                    break;
                }
                win_end_off = next_end;
                let k = keep(cj);
                kept.push(k);
                cj += 1;
                if k {
                    last_kept_end = cj;
                }
            }
            let (last_off, last_len) = self.chunk_meta(last_kept_end - 1);
            let read_len = (last_off + last_len as u64 - win_start_off) as usize;
            raw_buf.resize(read_len, 0);
            data.read_exact_at(win_start_off, &mut raw_buf)?;
            for (off, ck) in (ci..last_kept_end).enumerate() {
                if kept[off] {
                    let (ck_off, len) = self.chunk_meta(ck);
                    let rel = (ck_off - win_start_off) as usize;
                    on_chunk(ck, &raw_buf[rel..rel + len])?;
                }
            }
            ci = cj;
        }
        Ok(())
    }

    /// Stream ONLY surviving nodes (`node_rank` bit == 1) across `[start_ci..end_ci)` using
    /// 2 MiB batched sequential windows.
    pub(super) fn for_each_surviving_in_chunk_range(
        &self,
        start_ci: usize,
        end_ci: usize,
        node_rank: &BitRank,
        mut f: impl FnMut(u64, u32, RawNode) -> Result<()>,
    ) -> Result<()> {
        let mut xs = [0i32; CHUNK_NODES];
        let mut ys = [0i32; CHUNK_NODES];
        self.visit_chunk_range_raw(
            start_ci,
            end_ci,
            |ci| {
                let base_word = ci * (CHUNK_NODES / 64);
                let mut any = 0u64;
                for off in 0..(CHUNK_NODES / 64) {
                    any |= node_rank.word(base_word + off);
                }
                any != 0
            },
            |ci, bytes| {
                let base_word = ci * (CHUNK_NODES / 64);
                if let Some(ref rank) = self.id_rank {
                    let count = decode_xy_chunk(bytes, &mut xs, &mut ys);
                    let chunk_base = (ci as u64) * (CHUNK_NODES as u64);
                    for mb_idx in 0..(CHUNK_NODES / 64) {
                        let mut w = node_rank.word(base_word + mb_idx);
                        if w == 0 {
                            continue;
                        }
                        let pref = node_rank.prefix(base_word + mb_idx);
                        let mut seen_ones = 0u32;
                        while w != 0 {
                            let k = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let off = mb_idx * 64 + k;
                            if off >= count {
                                break;
                            }
                            let nidx = chunk_base + off as u64;
                            let id = rank.select(nidx);
                            f(
                                nidx,
                                pref + seen_ones,
                                RawNode {
                                    id,
                                    x: xs[off],
                                    y: ys[off],
                                },
                            )?;
                            seen_ones += 1;
                        }
                    }
                    return Ok(());
                }
                let mut pos = 0usize;
                let mut mb_idx = 0usize;
                let mut base_nidx = (ci as u64) * (CHUNK_NODES as u64);
                while pos < bytes.len() {
                    let payload_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                    let body = pos + 2;
                    let count = bytes[body] as usize;
                    let w = node_rank.word(base_word + mb_idx);
                    if w != 0 {
                        let last_k = (63 - w.leading_zeros()) as usize;
                        let max_k = last_k.min(count - 1);
                        let pref = node_rank.prefix(base_word + mb_idx);
                        let (_, mut id, mut x, mut y, mut p) = read_mini_block_header(bytes, body);
                        let mut seen_ones = 0u32;
                        if (w & 1) != 0 {
                            f(base_nidx, pref, RawNode { id, x, y })?;
                            seen_ones = 1;
                        }
                        for k in 1..=max_k {
                            id = id.wrapping_add(read_uvarint(bytes, &mut p) as i64);
                            x = (i64::from(x) + read_svarint(bytes, &mut p)) as i32;
                            y = (i64::from(y) + read_svarint(bytes, &mut p)) as i32;
                            if ((w >> k) & 1) != 0 {
                                f(base_nidx + k as u64, pref + seen_ones, RawNode { id, x, y })?;
                                seen_ones += 1;
                            }
                        }
                    }
                    base_nidx += count as u64;
                    mb_idx += 1;
                    pos = body + payload_len;
                }
                Ok(())
            },
        )
    }

    /// Decode columnar ID-less chunk `ci` from an already-loaded shard byte slice
    /// directly into caller-owned `(xs, ys)` stack arrays (returns node count in chunk).
    #[inline]
    pub(super) fn decode_xy_chunk_from_slice(
        &self,
        ci: usize,
        shard_bytes: &[u8],
        xs: &mut [i32; CHUNK_NODES],
        ys: &mut [i32; CHUNK_NODES],
    ) -> usize {
        debug_assert!(self.id_rank.is_some());
        let (start, len) = self.chunk_meta(ci);
        let s = start as usize;
        decode_xy_chunk(&shard_bytes[s..s + len], xs, ys)
    }

    fn resolve_payload_reqs<R: Copy>(
        &self,
        ci: usize,
        payload: &[u8],
        reqs: &[R],
        req_kv: impl Fn(R) -> (i64, u32),
        mut on_match: impl FnMut(u32, u64, RawNode) -> Result<()>,
    ) -> Result<()> {
        let base_nidx = (ci as u64) * (CHUNK_NODES as u64);
        if let Some(ref rank) = self.id_rank {
            let mut xs = [0i32; CHUNK_NODES];
            let mut ys = [0i32; CHUNK_NODES];
            let count = decode_xy_chunk(payload, &mut xs, &mut ys) as u64;
            let mut cursor = NodeIdRankCursor::new();
            for &req in reqs {
                let (nid, pay) = req_kv(req);
                if let Some(nidx) = rank.get_cached(nid, &mut cursor)
                    && nidx >= base_nidx
                    && nidx < base_nidx + count
                {
                    let off = (nidx - base_nidx) as usize;
                    on_match(
                        pay,
                        nidx,
                        RawNode {
                            id: nid,
                            x: xs[off],
                            y: ys[off],
                        },
                    )?;
                }
            }
            Ok(())
        } else {
            resolve_sorted_reqs_in_chunk(payload, base_nidx, reqs, req_kv, on_match)
        }
    }

    fn resolve_chunk_reqs_inner<R: Copy>(
        &self,
        ci: usize,
        reqs: &[R],
        raw_buf: &mut Vec<u8>,
        req_kv: impl Fn(R) -> (i64, u32),
        on_match: impl FnMut(u32, u64, RawNode) -> Result<()>,
    ) -> Result<()> {
        let data = self.data_for_chunk(ci);
        let (start, len) = self.chunk_meta(ci);
        let payload: &[u8] = if let Some(bytes) = data.as_slice() {
            &bytes[start as usize..start as usize + len]
        } else {
            raw_buf.resize(len, 0);
            data.read_exact_at(start, raw_buf)?;
            raw_buf.as_slice()
        };
        self.resolve_payload_reqs(ci, payload, reqs, req_kv, on_match)
    }

    /// Release RAM / file handle and delete shard `shard_idx` immediately.
    pub(super) fn drop_shard(&mut self, shard_idx: usize, budget: &MemoryBudget) {
        if let Some(shard) = self.shards[shard_idx].take() {
            shard.release(budget);
        }
    }

    /// Drop and delete all remaining shards.
    pub(super) fn drop_all_shards(&mut self, budget: &MemoryBudget) {
        for s in 0..self.shards.len() {
            self.drop_shard(s, budget);
        }
    }

    #[inline]
    fn data_for_chunk(&self, ci: usize) -> &ShardData {
        &self.shards[usize::from(self.chunk_shard[ci])]
            .as_ref()
            .expect("compact node shard already dropped")
            .data
    }

    /// Resolve a sorted slice of packed 12-byte `WayReq` requests falling inside chunk `ci`.
    pub(super) fn resolve_chunk_way_reqs(
        &self,
        ci: usize,
        reqs: &[WayReq],
        raw_buf: &mut Vec<u8>,
        on_match: impl FnMut(u32, u64, RawNode) -> Result<()>,
    ) -> Result<()> {
        self.resolve_chunk_reqs_inner(ci, reqs, raw_buf, |r| (r.nid(), r.slot), on_match)
    }

    /// Resolve a sorted slice of `(node_id, payload)` requests falling inside chunk `ci`.
    pub(super) fn resolve_chunk_reqs(
        &self,
        ci: usize,
        reqs: &[(i64, u32)],
        raw_buf: &mut Vec<u8>,
        on_match: impl FnMut(u32, u64, RawNode) -> Result<()>,
    ) -> Result<()> {
        self.resolve_chunk_reqs_inner(ci, reqs, raw_buf, |r| r, on_match)
    }

    /// Stream ONLY `(nidx, x, y)` directly in registers over `[start_ci..end_ci)` using
    /// 2 MiB batched sequential windows.
    pub(super) fn for_each_xy_in_chunk_range(
        &self,
        start_ci: usize,
        end_ci: usize,
        mut f: impl FnMut(u64, i32, i32) -> Result<()>,
    ) -> Result<()> {
        let id_less = self.id_rank.is_some();
        let mut xs = [0i32; CHUNK_NODES];
        let mut ys = [0i32; CHUNK_NODES];
        self.visit_chunk_range_raw(
            start_ci,
            end_ci,
            |_| true,
            |ci, bytes| {
                let base_nidx = (ci as u64) * (CHUNK_NODES as u64);
                if id_less {
                    let count = decode_xy_chunk(bytes, &mut xs, &mut ys);
                    for i in 0..count {
                        f(base_nidx + i as u64, xs[i], ys[i])?;
                    }
                    return Ok(());
                }
                let mut pos = 0usize;
                let mut nidx = base_nidx;
                while pos < bytes.len() {
                    let payload_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                    pos += 2;
                    let mb_end = pos + payload_len;
                    let count = bytes[pos] as usize;
                    pos += 1;
                    let mut x = i32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                    let mut y = i32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().unwrap());
                    pos += 16;
                    f(nidx, x, y)?;
                    nidx += 1;
                    for _ in 1..count {
                        let b0 = bytes[pos];
                        pos += 1;
                        if b0 >= 0x80 {
                            while bytes[pos] >= 0x80 {
                                pos += 1;
                            }
                            pos += 1;
                        }
                        x = (i64::from(x) + read_svarint(bytes, &mut pos)) as i32;
                        y = (i64::from(y) + read_svarint(bytes, &mut pos)) as i32;
                        f(nidx, x, y)?;
                        nidx += 1;
                    }
                    debug_assert_eq!(pos, mb_end);
                }
                Ok(())
            },
        )
    }
}
