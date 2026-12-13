//! Framed compression, spatial partitioning, and compact record codecs for the external pipeline.
use crate::build::{
    TileZooms, signed,
    spill::{BitRank, MemoryBudget, SpillWriter},
    strings::{FxHashMap, FxHashSet},
    varint,
};
use anyhow::{Result, ensure};
#[cfg(not(feature = "zstd"))]
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
#[cfg(feature = "zstd")]
use std::sync::OnceLock;
use std::{
    collections::BinaryHeap,
    io::{Read, Write},
    sync::Mutex,
};

pub(super) const WAY_FRAME_TARGET_BYTES: usize = 1024 * 1024;
pub(super) const NODE_FRAME_TARGET_BYTES: usize = 128 * 1024;
pub(super) const META_FRAME_TARGET_BYTES: usize = 256 * 1024;
pub(super) const WAY_META_SHARDS: usize = 32;

#[inline]
pub(super) fn pack_xy(x: i32, y: i32) -> u64 {
    (u64::from(x as u32) << 32) | u64::from(y as u32)
}

#[inline]
pub(super) fn unpack_xy(v: u64) -> (i32, i32) {
    ((v >> 32) as u32 as i32, (v as u32) as i32)
}

/// Thread-safe pool of lazily-created `SpillWriter` buckets named `{prefix}_{index_offset + i}.spill`.
pub(super) struct LazySpillPool<'a> {
    budget: &'a MemoryBudget,
    prefix: String,
    index_offset: usize,
    wbuf_cap: usize,
    writers: Vec<Mutex<Option<(String, SpillWriter<'a>)>>>,
}

impl<'a> LazySpillPool<'a> {
    pub(super) fn new(
        budget: &'a MemoryBudget,
        prefix: &str,
        count: usize,
        index_offset: usize,
        wbuf_cap: usize,
    ) -> Self {
        Self {
            budget,
            prefix: prefix.to_owned(),
            index_offset,
            wbuf_cap,
            writers: (0..count).map(|_| Mutex::new(None)).collect(),
        }
    }

    fn with_writer(
        &self,
        idx: usize,
        f: impl FnOnce(&mut SpillWriter<'a>) -> Result<()>,
    ) -> Result<()> {
        let mut guard = self.writers[idx].lock().unwrap();
        if guard.is_none() {
            let name = format!("{}_{}.spill", self.prefix, self.index_offset + idx);
            let w = self.budget.create_spill_writer(&name, self.wbuf_cap)?;
            *guard = Some((name, w));
        }
        f(&mut guard.as_mut().unwrap().1)
    }

    pub(super) fn write_all(&self, idx: usize, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.with_writer(idx, |w| Ok(w.write_all(data)?))
    }

    pub(super) fn write_frame(
        &self,
        idx: usize,
        raw_len: u32,
        is_compressed: bool,
        meta: u32,
        payload: &[u8],
    ) -> Result<()> {
        self.with_writer(idx, |w| {
            write_frame_raw(w, raw_len, is_compressed, meta, payload)
        })
    }

    pub(super) fn finish_all(self) -> Result<Vec<Option<String>>> {
        let mut names = vec![None; self.writers.len()];
        for (idx, m) in self.writers.into_iter().enumerate() {
            if let Some((name, w)) = m.into_inner().unwrap() {
                w.finish()?;
                names[idx] = Some(name);
            }
        }
        Ok(names)
    }
}

// ---------------------------------------------------------------------------
// Slice varint & I/O helpers
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn read_uvarint_slice(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return val;
        }
        shift += 7;
    }
}

#[inline]
pub(super) fn read_svarint_slice(bytes: &[u8], pos: &mut usize) -> i64 {
    let u = read_uvarint_slice(bytes, pos);
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

#[inline]
pub(super) fn skip_varints_slice(bytes: &[u8], pos: &mut usize, count: usize) {
    let mut p = *pos;
    for _ in 0..count {
        while (bytes[p] & 0x80) != 0 {
            p += 1;
        }
        p += 1;
    }
    *pos = p;
}

/// Read an exact fixed-size header or return `Ok(false)` on clean EOF at byte 0.
pub(super) fn read_exact_hdr_or_eof(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = r.read(&mut buf[filled..])?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            anyhow::bail!("unexpected EOF reading framed spill header");
        }
        filled += n;
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// Frame compression / decompression & unified 12-byte frame format
// ---------------------------------------------------------------------------

/// Reusable scratch frame compressor: uses Zstandard (`zstd` feature) when available,
/// falling back to pure-Rust SIMD `zlib-rs` when compiled with `--features build` only.
pub(super) struct FrameCompressor {
    #[cfg(feature = "zstd")]
    inner: zstd::bulk::Compressor<'static>,
    #[cfg(not(feature = "zstd"))]
    inner: Compress,
}

impl FrameCompressor {
    pub(super) fn new() -> Result<Self> {
        #[cfg(feature = "zstd")]
        {
            static LEVEL: OnceLock<i32> = OnceLock::new();
            let level = *LEVEL.get_or_init(|| {
                std::env::var("REGOL_ZSTD_LEVEL")
                    .ok()
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(-1)
            });
            Ok(Self {
                inner: zstd::bulk::Compressor::new(level)?,
            })
        }
        #[cfg(not(feature = "zstd"))]
        {
            Ok(Self {
                inner: Compress::new(Compression::fast(), false),
            })
        }
    }

    pub(super) fn compress(&mut self, raw: &[u8], out: &mut Vec<u8>) -> Result<bool> {
        if raw.len() < 1024 {
            return Ok(false);
        }
        #[cfg(feature = "zstd")]
        {
            let bound = zstd::zstd_safe::compress_bound(raw.len());
            out.clear();
            out.reserve(bound);
            let _ = self.inner.compress_to_buffer(raw, out)?;
            Ok(out.len() < raw.len() * 15 / 16)
        }
        #[cfg(not(feature = "zstd"))]
        {
            self.inner.reset();
            out.clear();
            out.reserve(raw.len() + 64);
            let mut in_pos = 0usize;
            loop {
                let before_in = self.inner.total_in() as usize;
                if out.len() == out.capacity() {
                    out.reserve(raw.len().saturating_sub(in_pos).max(4096));
                }
                let status = self
                    .inner
                    .compress_vec(&raw[in_pos..], out, FlushCompress::Finish)?;
                in_pos += (self.inner.total_in() as usize) - before_in;
                match status {
                    Status::StreamEnd => break,
                    Status::Ok => {}
                    Status::BufError => {
                        out.reserve(16 * 1024);
                    }
                }
            }
            Ok(out.len() < raw.len() * 15 / 16)
        }
    }

    /// Compress `raw` into an owned payload `Vec<u8>`, returning `(raw_len, is_compressed, payload)`
    /// and leaving `raw` empty.
    pub(super) fn compress_frame(
        &mut self,
        raw: &mut Vec<u8>,
        comp_buf: &mut Vec<u8>,
    ) -> Result<(u32, bool, Vec<u8>)> {
        let raw_len = raw.len() as u32;
        let compressed = self.compress(raw, comp_buf)?;
        let payload = if compressed {
            raw.clear();
            std::mem::take(comp_buf)
        } else {
            std::mem::take(raw)
        };
        Ok((raw_len, compressed, payload))
    }

    /// Compress `raw` into a borrowed payload slice (for immediate writing to a sink).
    pub(super) fn compress_frame_borrowed<'a>(
        &mut self,
        raw: &'a [u8],
        comp_buf: &'a mut Vec<u8>,
    ) -> Result<(u32, bool, &'a [u8])> {
        let raw_len = raw.len() as u32;
        let compressed = self.compress(raw, comp_buf)?;
        let payload = if compressed { comp_buf.as_slice() } else { raw };
        Ok((raw_len, compressed, payload))
    }
}

pub(super) struct FrameDecompressor {
    #[cfg(feature = "zstd")]
    inner: zstd::bulk::Decompressor<'static>,
    #[cfg(not(feature = "zstd"))]
    inner: Decompress,
}

impl FrameDecompressor {
    pub(super) fn new() -> Result<Self> {
        #[cfg(feature = "zstd")]
        {
            Ok(Self {
                inner: zstd::bulk::Decompressor::new()?,
            })
        }
        #[cfg(not(feature = "zstd"))]
        {
            Ok(Self {
                inner: Decompress::new(false),
            })
        }
    }

    pub(super) fn decompress(
        &mut self,
        comp: &[u8],
        raw_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        #[cfg(feature = "zstd")]
        {
            out.clear();
            out.reserve(raw_len);
            let written = self.inner.decompress_to_buffer(comp, out)?;
            ensure!(
                written == raw_len && out.len() == raw_len,
                "corrupt spill frame: expected {raw_len} bytes, got {written}"
            );
            Ok(())
        }
        #[cfg(not(feature = "zstd"))]
        {
            out.clear();
            out.reserve(raw_len);
            self.inner.reset(false);
            let mut in_pos = 0usize;
            loop {
                let before_in = self.inner.total_in() as usize;
                let status =
                    self.inner
                        .decompress_vec(&comp[in_pos..], out, FlushDecompress::Finish)?;
                in_pos += (self.inner.total_in() as usize) - before_in;
                match status {
                    Status::StreamEnd => break,
                    Status::Ok => {
                        if out.len() == out.capacity() {
                            out.reserve(4096);
                        }
                    }
                    Status::BufError => {
                        if out.len() == raw_len {
                            break;
                        }
                        out.reserve(raw_len.saturating_sub(out.len()).max(4096));
                    }
                }
            }
            ensure!(
                out.len() == raw_len,
                "corrupt spill frame: expected {raw_len} bytes, got {}",
                out.len()
            );
            Ok(())
        }
    }

    /// Return `payload` directly if uncompressed, or decompress into `scratch` and borrow it.
    pub(super) fn decode_or_borrow<'a>(
        &mut self,
        payload: &'a [u8],
        raw_len: usize,
        is_comp: bool,
        scratch: &'a mut Vec<u8>,
    ) -> Result<&'a [u8]> {
        if is_comp {
            self.decompress(payload, raw_len, scratch)?;
            Ok(scratch.as_slice())
        } else {
            Ok(payload)
        }
    }

    /// Return an owned decompressed buffer (or a copy of `payload` when uncompressed).
    pub(super) fn decode_owned(
        &mut self,
        payload: &[u8],
        raw_len: usize,
        is_comp: bool,
    ) -> Result<Vec<u8>> {
        if is_comp {
            let mut v = Vec::with_capacity(raw_len);
            self.decompress(payload, raw_len, &mut v)?;
            Ok(v)
        } else {
            Ok(payload.to_vec())
        }
    }
}

/// Write one compressed/raw frame with unified 12-byte header `[raw_len, comp_len, meta]`.
/// (`meta` stores `base_wfi` for way / way-meta frames and `0` for node frames.)
pub(super) fn write_frame_raw(
    w: &mut impl Write,
    raw_len: u32,
    is_compressed: bool,
    meta: u32,
    payload: &[u8],
) -> Result<()> {
    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(&raw_len.to_le_bytes());
    let comp_len = if is_compressed {
        payload.len() as u32
    } else {
        0u32
    };
    hdr[4..8].copy_from_slice(&comp_len.to_le_bytes());
    hdr[8..12].copy_from_slice(&meta.to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(payload)?;
    Ok(())
}

pub(super) struct FrameDesc {
    pub(super) blob_idx: u32,
    pub(super) raw_len: u32,
    pub(super) comp_len: u32,
    pub(super) meta: u32,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Index all 12-byte-header frames inside a contiguous blob without copying payloads.
pub(super) fn index_frames(blob: &[u8], blob_idx: u32, out: &mut Vec<FrameDesc>) -> Result<()> {
    let mut pos = 0usize;
    while pos < blob.len() {
        ensure!(pos + 12 <= blob.len(), "truncated spill frame header");
        let raw_len = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
        let comp_len = u32::from_le_bytes(blob[pos + 4..pos + 8].try_into().unwrap());
        let meta = u32::from_le_bytes(blob[pos + 8..pos + 12].try_into().unwrap());
        pos += 12;
        let read_len = if comp_len == 0 { raw_len } else { comp_len } as usize;
        ensure!(
            pos + read_len <= blob.len(),
            "truncated spill frame payload"
        );
        out.push(FrameDesc {
            blob_idx,
            raw_len,
            comp_len,
            meta,
            start: pos,
            end: pos + read_len,
        });
        pos += read_len;
    }
    Ok(())
}

/// Streaming reader over unified 12-byte-header frames (`ext_node_sb`, `ext_way_sb`, `ext_way_meta`).
pub(super) struct FrameStreamReader<R: Read> {
    rdr: R,
    dec: FrameDecompressor,
    comp: Vec<u8>,
    raw: Vec<u8>,
}

impl<R: Read> FrameStreamReader<R> {
    pub(super) fn new(rdr: R) -> Result<Self> {
        Ok(Self {
            rdr,
            dec: FrameDecompressor::new()?,
            comp: Vec::new(),
            raw: Vec::new(),
        })
    }

    pub(super) fn reset_reader(&mut self, rdr: R) {
        self.rdr = rdr;
        self.raw.clear();
    }

    pub(super) fn next_frame(&mut self) -> Result<Option<(u32, &[u8])>> {
        let mut hdr = [0u8; 12];
        if !read_exact_hdr_or_eof(&mut self.rdr, &mut hdr)? {
            return Ok(None);
        }
        let raw_len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let comp_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let meta = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if comp_len == 0 {
            self.raw.resize(raw_len, 0);
            self.rdr.read_exact(&mut self.raw)?;
        } else {
            self.comp.resize(comp_len, 0);
            self.rdr.read_exact(&mut self.comp)?;
            self.dec.decompress(&self.comp, raw_len, &mut self.raw)?;
        }
        Ok(Some((meta, &self.raw)))
    }
}

// ---------------------------------------------------------------------------
// Adaptive Equal-Weight Spatial Partition
// ---------------------------------------------------------------------------

/// Adaptive equal-weight quadtree spatial partition (`up to 2048 balanced quadrants + 1 wide bucket`)
/// built from sampled `CompactNodeStore` node coordinates so geographically skewed datasets
/// split evenly across workers and stream directly into RAM in Stage 6d.
const SP_LUT_MAX_ZOOM: u32 = 8;
const SP_LUT_KEYS: usize = 1 << (2 * SP_LUT_MAX_ZOOM + 1); // 131_072 entries (256 KiB flat LUT)
const SP_MAX_ZOOM: u32 = 10;
const SP_DEEP_SENTINEL: u16 = u16::MAX;

pub(super) struct SpatialPartition {
    lut: Vec<u16>,
    deep_leaves: FxHashMap<u32, u16>,
    leaf_keys: Vec<u32>,
    pub(super) num_buckets: usize,
    pub(super) max_leaf_zoom: u32,
}

fn fill_lut_subtree(lut: &mut [u16], key: u32, val: u16) {
    let idx = key as usize;
    if idx >= SP_LUT_KEYS {
        return;
    }
    lut[idx] = val;
    let first_child = key << 2;
    if (first_child as usize) < SP_LUT_KEYS {
        for q in 0..4u32 {
            fill_lut_subtree(lut, first_child | q, val);
        }
    }
}

impl SpatialPartition {
    pub(super) fn from_samples(
        spatial_samples: &FxHashMap<u32, u64>,
        zooms: TileZooms,
        target_buckets: usize,
    ) -> Self {
        let target = target_buckets.clamp(1, 2048);
        let step = match zooms {
            TileZooms::Consecutive => 1u32,
            TileZooms::Even => 2u32,
        };
        let mut weights: FxHashMap<u32, u64> = FxHashMap::default();
        for (&k, &w) in spatial_samples {
            let mut cur = k;
            while cur != 0 {
                *weights.entry(cur).or_insert(0) += w;
                cur >>= 2;
            }
        }
        let mut active_leaves: FxHashSet<u32> = FxHashSet::default();
        active_leaves.insert(1);
        if let Some(&root_w) = weights.get(&1)
            && root_w > 0
        {
            let mut heap: BinaryHeap<(u64, u32)> = BinaryHeap::new();
            heap.push((root_w, 1));
            let fanout = 1u32 << (2 * step);
            let mut children: Vec<(u64, u32)> = Vec::with_capacity(fanout as usize);
            while let Some((w, key)) = heap.pop() {
                let z = key.ilog2() / 2;
                if z + step > SP_MAX_ZOOM || w <= 1 {
                    continue;
                }
                children.clear();
                let base = key << (2 * step);
                for q in 0..fanout {
                    let ck = base | q;
                    if let Some(&cw) = weights.get(&ck)
                        && cw > 0
                    {
                        children.push((cw, ck));
                    }
                }
                if children.is_empty() {
                    continue;
                }
                let next_count = active_leaves.len() - 1 + children.len();
                if next_count > target && children.len() > 1 {
                    continue;
                }
                active_leaves.remove(&key);
                for &(cw, ck) in &children {
                    active_leaves.insert(ck);
                    heap.push((cw, ck));
                }
            }
        }

        let mut leaf_keys: Vec<u32> = active_leaves.into_iter().collect();
        leaf_keys.sort_unstable();
        let num_buckets = leaf_keys.len();
        let wide_u16 = num_buckets as u16;
        let mut lut = vec![wide_u16; SP_LUT_KEYS];
        let mut deep_leaves: FxHashMap<u32, u16> = FxHashMap::default();
        let mut max_leaf_zoom = 0u32;
        for (sb, &lk) in leaf_keys.iter().enumerate() {
            let lz = lk.ilog2() / 2;
            max_leaf_zoom = max_leaf_zoom.max(lz);
            if lz <= SP_LUT_MAX_ZOOM {
                fill_lut_subtree(&mut lut, lk, sb as u16);
            } else {
                deep_leaves.insert(lk, sb as u16);
                let k8 = lk >> ((lz - SP_LUT_MAX_ZOOM) * 2);
                lut[k8 as usize] = SP_DEEP_SENTINEL;
            }
        }
        Self {
            lut,
            deep_leaves,
            leaf_keys,
            num_buckets,
            max_leaf_zoom,
        }
    }

    #[inline]
    pub(super) fn wide_bucket(&self) -> usize {
        self.num_buckets
    }

    #[inline]
    pub(super) fn total_buckets(&self) -> usize {
        self.num_buckets + 1
    }

    #[inline]
    pub(super) fn bucket_of_cell(&self, c: u32) -> usize {
        let d = c.ilog2() / 2;
        if d <= SP_LUT_MAX_ZOOM {
            let v = self.lut[c as usize];
            return if v == SP_DEEP_SENTINEL {
                self.num_buckets
            } else {
                usize::from(v)
            };
        }
        let k8 = c >> ((d - SP_LUT_MAX_ZOOM) * 2);
        let v = self.lut[k8 as usize];
        if v != SP_DEEP_SENTINEL {
            return usize::from(v);
        }
        let k9 = c >> ((d - 9) * 2);
        if let Some(&sb) = self.deep_leaves.get(&k9) {
            return usize::from(sb);
        }
        if d >= 10 {
            let k10 = c >> ((d - 10) * 2);
            if let Some(&sb) = self.deep_leaves.get(&k10) {
                return usize::from(sb);
            }
        }
        self.num_buckets
    }

    #[inline]
    pub(super) fn leaf_of_tile(&self, tile_key: u32) -> Option<usize> {
        let sb = self.bucket_of_cell(tile_key);
        if sb < self.num_buckets {
            Some(sb)
        } else {
            None
        }
    }

    /// Return all spatial bucket leaves strictly inside a coarse directory leaf `tile_key`.
    pub(super) fn leaves_under_tile(&self, tile_key: u32) -> Vec<usize> {
        let tz = tile_key.ilog2() / 2;
        let mut out = Vec::new();
        for (sb, &lk) in self.leaf_keys.iter().enumerate() {
            let lz = lk.ilog2() / 2;
            if lz > tz && (lk >> ((lz - tz) * 2)) == tile_key {
                out.push(sb);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Compact Node, Way, Way-Meta, Staged-Way, Relation, and Tile-Bucket Codecs
// ---------------------------------------------------------------------------

/// Compact 26-byte-header node feature record written directly to any `Write` sink.
pub(super) fn write_compact_node_feat(
    w: &mut impl Write,
    feat_idx: u32,
    obj_id: i64,
    flags: u16,
    x: i32,
    y: i32,
    tags: &[u8],
) -> Result<()> {
    let mut hdr = [0u8; 26];
    hdr[0..4].copy_from_slice(&feat_idx.to_le_bytes());
    hdr[4..12].copy_from_slice(&obj_id.to_le_bytes());
    hdr[12..14].copy_from_slice(&flags.to_le_bytes());
    hdr[14..18].copy_from_slice(&x.to_le_bytes());
    hdr[18..22].copy_from_slice(&y.to_le_bytes());
    hdr[22..26].copy_from_slice(&(tags.len() as u32).to_le_bytes());
    w.write_all(&hdr)?;
    if !tags.is_empty() {
        w.write_all(tags)?;
    }
    Ok(())
}

/// Zero-copy node frame scanner: yields byte ranges `(tag_start..tag_end)` directly inside `b`.
pub(super) fn decode_node_frame_zero_copy(
    b: &[u8],
    mut on_node: impl FnMut(u32, i64, u16, [i32; 4], u32, u32) -> Result<()>,
) -> Result<()> {
    let mut p = 0usize;
    while p < b.len() {
        ensure!(p + 26 <= b.len(), "truncated compact node record");
        let feat_idx = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        let obj_id = i64::from_le_bytes(b[p + 4..p + 12].try_into().unwrap());
        let flags = u16::from_le_bytes(b[p + 12..p + 14].try_into().unwrap());
        let x = i32::from_le_bytes(b[p + 14..p + 18].try_into().unwrap());
        let y = i32::from_le_bytes(b[p + 18..p + 22].try_into().unwrap());
        let tag_len = u32::from_le_bytes(b[p + 22..p + 26].try_into().unwrap()) as usize;
        p += 26;
        let tag_start = p as u32;
        p += tag_len;
        ensure!(p <= b.len(), "truncated compact node tags");
        let tag_end = p as u32;
        on_node(feat_idx, obj_id, flags, [x, y, x, y], tag_start, tag_end)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_compact_way_rec(
    out: &mut Vec<u8>,
    prev_local: &mut u32,
    local_idx: u32,
    prev_id: &mut i64,
    id: i64,
    flags: u16,
    bounds: [i32; 4],
    tags: &[u8],
    coords: &[u8],
    fnodes_nidx: &[u64],
) {
    varint(out, u64::from(local_idx - *prev_local));
    *prev_local = local_idx;
    signed(out, id - *prev_id);
    *prev_id = id;
    varint(out, u64::from(flags));
    out.extend_from_slice(&bounds[0].to_le_bytes());
    out.extend_from_slice(&bounds[1].to_le_bytes());
    varint(out, (i64::from(bounds[2]) - i64::from(bounds[0])) as u64);
    varint(out, (i64::from(bounds[3]) - i64::from(bounds[1])) as u64);
    varint(out, tags.len() as u64);
    varint(out, coords.len() as u64);
    varint(out, fnodes_nidx.len() as u64);
    out.extend_from_slice(tags);
    out.extend_from_slice(coords);
    let mut prev_nidx = 0i64;
    for &nidx in fnodes_nidx {
        let ni = nidx as i64;
        signed(out, ni - prev_nidx);
        prev_nidx = ni;
    }
}

/// Zero-copy way frame scanner: yields byte ranges `(tag_start..tag_end, coord_start..coord_end)`
/// directly inside `b` without copying `tags` or `coords`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_way_frame_zero_copy(
    b: &[u8],
    base_wfi: u32,
    way_base: u32,
    node_rank: &BitRank,
    fnodes: &mut Vec<u32>,
    mut on_way: impl FnMut(u32, i64, u16, [i32; 4], u32, u32, u32, u32, &[u32]) -> Result<()>,
) -> Result<()> {
    let mut p = 0usize;
    let mut prev_local = 0u32;
    let mut prev_id = 0i64;
    while p < b.len() {
        prev_local += read_uvarint_slice(b, &mut p) as u32;
        let id = prev_id + read_svarint_slice(b, &mut p);
        prev_id = id;
        let flags = read_uvarint_slice(b, &mut p) as u16;
        let x1 = i32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        let y1 = i32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap());
        p += 8;
        let dx = read_uvarint_slice(b, &mut p);
        let dy = read_uvarint_slice(b, &mut p);
        let feat_idx = way_base + base_wfi + prev_local;
        let obj_id = id * 4 + 1;
        let bounds = [
            x1,
            y1,
            (i64::from(x1) + dx as i64) as i32,
            (i64::from(y1) + dy as i64) as i32,
        ];
        let tag_len = read_uvarint_slice(b, &mut p) as usize;
        let coord_len = read_uvarint_slice(b, &mut p) as usize;
        let fnode_len = read_uvarint_slice(b, &mut p) as usize;
        let tag_start = p as u32;
        p += tag_len;
        let tag_end = p as u32;
        let coord_start = p as u32;
        p += coord_len;
        let coord_end = p as u32;
        fnodes.clear();
        if fnode_len > 0 {
            fnodes.reserve(fnode_len);
            let mut prev_nidx = 0i64;
            for _ in 0..fnode_len {
                prev_nidx += read_svarint_slice(b, &mut p);
                fnodes.push(node_rank.get(prev_nidx as u64));
            }
        }
        on_way(
            feat_idx,
            obj_id,
            flags,
            bounds,
            tag_start,
            tag_end,
            coord_start,
            coord_end,
            fnodes,
        )?;
    }
    Ok(())
}

/// Compact way metadata record `(rel_wfi, bounds, est_bytes, fnodes_nidx)` for Stage 6a.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn encode_way_meta_rec(
    out: &mut Vec<u8>,
    prev_local: &mut u32,
    local_idx: u32,
    px: &mut i32,
    py: &mut i32,
    bounds: [i32; 4],
    est: u64,
    fnodes_nidx: &[u64],
) {
    varint(out, u64::from(local_idx - *prev_local));
    *prev_local = local_idx;
    signed(out, i64::from(bounds[0]) - i64::from(*px));
    signed(out, i64::from(bounds[1]) - i64::from(*py));
    *px = bounds[0];
    *py = bounds[1];
    varint(out, (i64::from(bounds[2]) - i64::from(bounds[0])) as u64);
    varint(out, (i64::from(bounds[3]) - i64::from(bounds[1])) as u64);
    varint(out, est);
    varint(out, fnodes_nidx.len() as u64);
    let mut prev_nidx = 0i64;
    for &nidx in fnodes_nidx {
        let ni = nidx as i64;
        signed(out, ni - prev_nidx);
        prev_nidx = ni;
    }
}

/// Decode all way metadata records from a single decompressed `ext_way_meta_*.spill` frame.
pub(super) fn decode_way_meta_frame(
    b: &[u8],
    base_wfi: u32,
    node_rank: &BitRank,
    need_fnodes: bool,
    fnodes_out: &mut Vec<u32>,
    mut on_way: impl FnMut(u32, [i32; 4], u64, &[u32]) -> Result<()>,
) -> Result<()> {
    let mut p = 0usize;
    let mut prev_local = 0u32;
    let mut prev_x = 0i32;
    let mut prev_y = 0i32;
    while p < b.len() {
        prev_local += read_uvarint_slice(b, &mut p) as u32;
        let rel_wfi = base_wfi + prev_local;
        let x1 = (i64::from(prev_x) + read_svarint_slice(b, &mut p)) as i32;
        let y1 = (i64::from(prev_y) + read_svarint_slice(b, &mut p)) as i32;
        prev_x = x1;
        prev_y = y1;
        let dx = read_uvarint_slice(b, &mut p);
        let dy = read_uvarint_slice(b, &mut p);
        let bounds = [
            x1,
            y1,
            (i64::from(x1) + dx as i64) as i32,
            (i64::from(y1) + dy as i64) as i32,
        ];
        let est = read_uvarint_slice(b, &mut p);
        let fnode_len = read_uvarint_slice(b, &mut p) as usize;
        fnodes_out.clear();
        if need_fnodes && fnode_len > 0 {
            fnodes_out.reserve(fnode_len);
            let mut prev_nidx = 0i64;
            for _ in 0..fnode_len {
                prev_nidx += read_svarint_slice(b, &mut p);
                fnodes_out.push(node_rank.get(prev_nidx as u64));
            }
        } else if fnode_len > 0 {
            skip_varints_slice(b, &mut p, fnode_len);
        }
        on_way(rel_wfi, bounds, est, fnodes_out)?;
    }
    Ok(())
}

pub(super) struct StagedWayRec {
    pub(super) id: i64,
    pub(super) flags: u16,
    pub(super) bounds: [i32; 4],
    pub(super) tags: Vec<u8>,
    pub(super) coords: Vec<u8>,
    pub(super) fnodes_nidx: Vec<u64>,
}

/// Decode all ways from a decompressed way frame into owned `StagedWayRec`s
/// (used only in the rare unsorted-ways external sort fallback).
pub(super) fn decode_way_frame_owned(
    b: &[u8],
    mut on_rec: impl FnMut(StagedWayRec) -> Result<()>,
) -> Result<()> {
    let mut p = 0usize;
    let mut prev_id = 0i64;
    while p < b.len() {
        let _ = read_uvarint_slice(b, &mut p);
        let id = prev_id + read_svarint_slice(b, &mut p);
        prev_id = id;
        let flags = read_uvarint_slice(b, &mut p) as u16;
        let x1 = i32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        let y1 = i32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap());
        p += 8;
        let dx = read_uvarint_slice(b, &mut p);
        let dy = read_uvarint_slice(b, &mut p);
        let bounds = [
            x1,
            y1,
            (i64::from(x1) + dx as i64) as i32,
            (i64::from(y1) + dy as i64) as i32,
        ];
        let tag_len = read_uvarint_slice(b, &mut p) as usize;
        let coord_len = read_uvarint_slice(b, &mut p) as usize;
        let fnode_len = read_uvarint_slice(b, &mut p) as usize;
        let tags = b[p..p + tag_len].to_vec();
        p += tag_len;
        let coords = b[p..p + coord_len].to_vec();
        p += coord_len;
        let mut fnodes_nidx = Vec::with_capacity(fnode_len);
        let mut prev_nidx = 0i64;
        for _ in 0..fnode_len {
            prev_nidx += read_svarint_slice(b, &mut p);
            fnodes_nidx.push(prev_nidx as u64);
        }
        on_rec(StagedWayRec {
            id,
            flags,
            bounds,
            tags,
            coords,
            fnodes_nidx,
        })?;
    }
    Ok(())
}

pub(super) fn write_staged_way(w: &mut impl Write, rec: &StagedWayRec) -> Result<()> {
    let mut hdr = [0u8; 38];
    hdr[0..8].copy_from_slice(&rec.id.to_le_bytes());
    hdr[8..10].copy_from_slice(&rec.flags.to_le_bytes());
    hdr[10..14].copy_from_slice(&rec.bounds[0].to_le_bytes());
    hdr[14..18].copy_from_slice(&rec.bounds[1].to_le_bytes());
    hdr[18..22].copy_from_slice(&rec.bounds[2].to_le_bytes());
    hdr[22..26].copy_from_slice(&rec.bounds[3].to_le_bytes());
    hdr[26..30].copy_from_slice(&(rec.tags.len() as u32).to_le_bytes());
    hdr[30..34].copy_from_slice(&(rec.coords.len() as u32).to_le_bytes());
    hdr[34..38].copy_from_slice(&(rec.fnodes_nidx.len() as u32).to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(&rec.tags)?;
    w.write_all(&rec.coords)?;
    for &nidx in &rec.fnodes_nidx {
        w.write_all(&nidx.to_le_bytes())?;
    }
    Ok(())
}

pub(super) fn read_staged_way(r: &mut impl Read) -> Result<Option<StagedWayRec>> {
    let mut hdr = [0u8; 38];
    if !read_exact_hdr_or_eof(r, &mut hdr)? {
        return Ok(None);
    }
    let id = i64::from_le_bytes(hdr[0..8].try_into().unwrap());
    let flags = u16::from_le_bytes(hdr[8..10].try_into().unwrap());
    let bounds = [
        i32::from_le_bytes(hdr[10..14].try_into().unwrap()),
        i32::from_le_bytes(hdr[14..18].try_into().unwrap()),
        i32::from_le_bytes(hdr[18..22].try_into().unwrap()),
        i32::from_le_bytes(hdr[22..26].try_into().unwrap()),
    ];
    let tag_len = u32::from_le_bytes(hdr[26..30].try_into().unwrap()) as usize;
    let coord_len = u32::from_le_bytes(hdr[30..34].try_into().unwrap()) as usize;
    let fnode_len = u32::from_le_bytes(hdr[34..38].try_into().unwrap()) as usize;
    let mut tags = vec![0u8; tag_len];
    r.read_exact(&mut tags)?;
    let mut coords = vec![0u8; coord_len];
    r.read_exact(&mut coords)?;
    let mut fbytes = vec![0u8; fnode_len * 8];
    r.read_exact(&mut fbytes)?;
    let fnodes_nidx: Vec<u64> = fbytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect();
    Ok(Some(StagedWayRec {
        id,
        flags,
        bounds,
        tags,
        coords,
        fnodes_nidx,
    }))
}

// ---------------------------------------------------------------------------
// Relations-only spill record (`ext_rel_sb_*.spill`, 38-byte header)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn write_rel_feature_rec(
    w: &mut impl Write,
    feat_idx: u32,
    obj_id: i64,
    flags: u16,
    bounds: [i32; 4],
    tags: &[u8],
    members: &[(u32, u32, u16)], // (child_fi, role_code_or_off, local_len)
    local_role_bytes: &[u8],
) -> Result<()> {
    let mut hdr = [0u8; 38];
    hdr[0..4].copy_from_slice(&feat_idx.to_le_bytes());
    hdr[4..12].copy_from_slice(&obj_id.to_le_bytes());
    hdr[12..14].copy_from_slice(&flags.to_le_bytes());
    hdr[14..18].copy_from_slice(&bounds[0].to_le_bytes());
    hdr[18..22].copy_from_slice(&bounds[1].to_le_bytes());
    hdr[22..26].copy_from_slice(&bounds[2].to_le_bytes());
    hdr[26..30].copy_from_slice(&bounds[3].to_le_bytes());
    hdr[30..34].copy_from_slice(&(tags.len() as u32).to_le_bytes());
    hdr[34..38].copy_from_slice(&(members.len() as u32).to_le_bytes());
    w.write_all(&hdr)?;
    if !tags.is_empty() {
        w.write_all(tags)?;
    }
    for &(child_fi, role_code_or_off, local_len) in members {
        w.write_all(&child_fi.to_le_bytes())?;
        if (role_code_or_off & 0x8000_0000) == 0 {
            w.write_all(&(role_code_or_off as u16).to_le_bytes())?;
        } else {
            ensure!(
                local_len < 0x8000,
                "OSM relation member role exceeds 32767 bytes ({local_len})"
            );
            let off = (role_code_or_off & 0x7fff_ffff) as usize;
            let len = local_len as usize;
            w.write_all(&(local_len | 0x8000).to_le_bytes())?;
            w.write_all(&local_role_bytes[off..off + len])?;
        }
    }
    Ok(())
}

pub(super) struct ReadRelBuf {
    pub(super) feat_idx: u32,
    pub(super) obj_id: i64,
    pub(super) flags: u16,
    pub(super) bounds: [i32; 4],
    pub(super) tags: Vec<u8>,
    pub(super) member_count: u32,
    pub(super) member_raw: Vec<u8>,
}

impl ReadRelBuf {
    pub(super) fn new() -> Self {
        Self {
            feat_idx: 0,
            obj_id: 0,
            flags: 0,
            bounds: [0; 4],
            tags: Vec::new(),
            member_count: 0,
            member_raw: Vec::new(),
        }
    }

    pub(super) fn read_next(&mut self, r: &mut impl Read) -> Result<bool> {
        let mut hdr = [0u8; 38];
        if !read_exact_hdr_or_eof(r, &mut hdr)? {
            return Ok(false);
        }
        self.feat_idx = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        self.obj_id = i64::from_le_bytes(hdr[4..12].try_into().unwrap());
        self.flags = u16::from_le_bytes(hdr[12..14].try_into().unwrap());
        self.bounds = [
            i32::from_le_bytes(hdr[14..18].try_into().unwrap()),
            i32::from_le_bytes(hdr[18..22].try_into().unwrap()),
            i32::from_le_bytes(hdr[22..26].try_into().unwrap()),
            i32::from_le_bytes(hdr[26..30].try_into().unwrap()),
        ];
        let tag_len = u32::from_le_bytes(hdr[30..34].try_into().unwrap()) as usize;
        self.member_count = u32::from_le_bytes(hdr[34..38].try_into().unwrap());

        self.tags.resize(tag_len, 0);
        if tag_len > 0 {
            r.read_exact(&mut self.tags)?;
        }
        self.member_raw.clear();
        for _ in 0..self.member_count {
            let mut mh = [0u8; 6];
            r.read_exact(&mut mh)?;
            self.member_raw.extend_from_slice(&mh);
            let rw = u16::from_le_bytes([mh[4], mh[5]]);
            if (rw & 0x8000) != 0 {
                let len = (rw & 0x7fff) as usize;
                let start = self.member_raw.len();
                self.member_raw.resize(start + len, 0);
                r.read_exact(&mut self.member_raw[start..])?;
            }
        }
        Ok(true)
    }
}

pub(super) enum RawRole<'a> {
    Code(u16),
    Local(&'a [u8]),
}

/// Iterate `count` serialized relation members starting at `bytes[*pos..]`, advancing `*pos`.
#[inline]
pub(super) fn for_each_raw_member<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    count: usize,
    mut on_member: impl FnMut(u32, RawRole<'a>) -> Result<()>,
) -> Result<()> {
    for _ in 0..count {
        let p = *pos;
        let child_fi = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
        let rw = u16::from_le_bytes([bytes[p + 4], bytes[p + 5]]);
        *pos = p + 6;
        let role = if (rw & 0x8000) == 0 {
            RawRole::Code(rw)
        } else {
            let len = (rw & 0x7fff) as usize;
            let s = *pos;
            *pos = s + len;
            RawRole::Local(&bytes[s..s + len])
        };
        on_member(child_fi, role)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tile Sub-Bucket Record Codec (`ext_wide_sub_*.spill` & `ext_sub_*.spill`)
// ---------------------------------------------------------------------------

pub(super) const BM_POINT: u8 = 1 << 0;
pub(super) const BM_TEX: u8 = 1 << 1;
pub(super) const BM_TAGS: u8 = 1 << 2;
pub(super) const BM_COORDS: u8 = 1 << 3;
pub(super) const BM_FNODES: u8 = 1 << 4;
pub(super) const BM_PARENTS: u8 = 1 << 5;
pub(super) const BM_MEMBERS: u8 = 1 << 6;

#[allow(clippy::too_many_arguments)]
pub(super) fn write_bucket_rec(
    w: &mut impl Write,
    enc: &mut Vec<u8>,
    tile_idx: u32,
    feat_idx: u32,
    obj_id: i64,
    flags: u16,
    bounds: [i32; 4],
    tex: u32,
    tags: &[u8],
    coords: &[u8],
    fnodes: &[u32],
    parents: &[u32],
    member_count: u32,
    member_raw: &[u8],
) -> Result<()> {
    let is_point = bounds[0] == bounds[2] && bounds[1] == bounds[3];
    let mut mask = 0u8;
    if is_point {
        mask |= BM_POINT;
    }
    if tex != u32::MAX {
        mask |= BM_TEX;
    }
    if !tags.is_empty() {
        mask |= BM_TAGS;
    }
    if !coords.is_empty() {
        mask |= BM_COORDS;
    }
    if !fnodes.is_empty() {
        mask |= BM_FNODES;
    }
    if !parents.is_empty() {
        mask |= BM_PARENTS;
    }
    if member_count > 0 {
        mask |= BM_MEMBERS;
    }
    enc.clear();
    enc.extend_from_slice(&tile_idx.to_le_bytes());
    enc.extend_from_slice(&feat_idx.to_le_bytes());
    enc.extend_from_slice(&obj_id.to_le_bytes());
    enc.extend_from_slice(&flags.to_le_bytes());
    enc.push(mask);
    enc.extend_from_slice(&bounds[0].to_le_bytes());
    enc.extend_from_slice(&bounds[1].to_le_bytes());
    if !is_point {
        enc.extend_from_slice(&bounds[2].to_le_bytes());
        enc.extend_from_slice(&bounds[3].to_le_bytes());
    }
    if tex != u32::MAX {
        enc.extend_from_slice(&tex.to_le_bytes());
    }
    if !tags.is_empty() {
        varint(enc, tags.len() as u64);
        enc.extend_from_slice(tags);
    }
    if !coords.is_empty() {
        varint(enc, coords.len() as u64);
        enc.extend_from_slice(coords);
    }
    if !fnodes.is_empty() {
        varint(enc, fnodes.len() as u64);
        for &f in fnodes {
            enc.extend_from_slice(&f.to_le_bytes());
        }
    }
    if !parents.is_empty() {
        varint(enc, parents.len() as u64);
        for &p in parents {
            enc.extend_from_slice(&p.to_le_bytes());
        }
    }
    if member_count > 0 {
        varint(enc, u64::from(member_count));
        enc.extend_from_slice(member_raw);
    }
    w.write_all(enc)?;
    Ok(())
}
