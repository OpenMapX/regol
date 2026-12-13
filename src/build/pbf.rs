// Zero-copy streaming OSM PBF wire-format decoder (fileformat.proto & osmformat.proto).
// Metadata fields are skipped cleanly without allocation. Each frame is decoded independently.
use super::{
    BuildOptions,
    compact_nodes::{AtomicBitSet, CompactNodeBuilder, CompactNodeStore, XyBloomFilter},
    dictionary::{BoundedDictCounter, Dictionary},
    directory::cell,
    object_id,
    spill::{MemoryBudget, advise_dontneed, read_file_exact_at, show_progress},
    stage::{self, RawMember, RawNode, RawRelation, RawStage, RawTaggedNode, RawWay, WorkerStage},
    strings::FxHashMap,
    tags::{area_way_encoded, encode_key_bytes, encode_val_bytes},
    worker_count,
};
use anyhow::{Context, Result, bail, ensure};
use flate2::{Decompress, FlushDecompress, Status};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Seek, SeekFrom},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

const MAX_BLOB: usize = 32 * 1024 * 1024;

#[derive(Default, Clone)]
pub(super) struct Header {
    pub required: Vec<String>,
    pub timestamp: Option<u64>,
    pub sequence: u64,
}

// ---------------------------------------------------------------------------
// Minimal zero-copy protobuf wire-format cursor (100% safe Rust)
// ---------------------------------------------------------------------------

struct Wire<'a> {
    buf: &'a [u8],
}

impl<'a> Wire<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    fn varint(&mut self) -> Result<u64> {
        // Fast path for 1-byte varints (most tags, lengths, small deltas).
        let b0 = *self.buf.first().context("truncated protobuf varint")?;
        if b0 < 0x80 {
            self.buf = &self.buf[1..];
            return Ok(u64::from(b0));
        }
        self.varint_slow()
    }

    #[inline(never)]
    fn varint_slow(&mut self) -> Result<u64> {
        let mut val = 0u64;
        let mut shift = 0u32;
        for i in 0..10 {
            let b = *self.buf.get(i).context("truncated protobuf varint")?;
            if i == 9 && b > 1 {
                bail!("protobuf varint overflow");
            }
            val |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                self.buf = &self.buf[i + 1..];
                return Ok(val);
            }
            shift += 7;
        }
        bail!("protobuf varint overflow")
    }

    #[inline]
    fn sint64(&mut self) -> Result<i64> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    #[inline]
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.varint()?).context("protobuf length overflow")?;
        ensure!(
            len <= self.buf.len(),
            "truncated protobuf length-delimited field"
        );
        let (head, tail) = self.buf.split_at(len);
        self.buf = tail;
        Ok(head)
    }

    #[inline]
    fn next_tag(&mut self) -> Result<Option<(u32, u8)>> {
        if self.buf.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let wire_type = (key & 7) as u8;
        let field = u32::try_from(key >> 3).context("invalid protobuf field number")?;
        ensure!(field != 0, "zero protobuf field number");
        Ok(Some((field, wire_type)))
    }

    #[inline]
    fn skip(&mut self, wire_type: u8) -> Result<()> {
        match wire_type {
            0 => {
                let _ = self.varint()?;
            }
            1 => {
                ensure!(self.buf.len() >= 8, "truncated 64-bit protobuf field");
                self.buf = &self.buf[8..];
            }
            2 => {
                let _ = self.bytes()?;
            }
            5 => {
                ensure!(self.buf.len() >= 4, "truncated 32-bit protobuf field");
                self.buf = &self.buf[4..];
            }
            _ => bail!("unsupported protobuf wire type {wire_type}"),
        }
        Ok(())
    }
}

#[inline]
fn decode_packed_u32(slice: &[u8], out: &mut Vec<u32>) -> Result<()> {
    let mut w = Wire::new(slice);
    while !w.is_empty() {
        out.push(w.varint()? as u32);
    }
    Ok(())
}

#[inline]
fn decode_packed_i32(slice: &[u8], out: &mut Vec<i32>) -> Result<()> {
    let mut w = Wire::new(slice);
    while !w.is_empty() {
        out.push(w.varint()? as i32);
    }
    Ok(())
}

#[inline]
fn decode_packed_sint64(slice: &[u8], out: &mut Vec<i64>) -> Result<()> {
    let mut w = Wire::new(slice);
    while !w.is_empty() {
        out.push(w.sint64()?);
    }
    Ok(())
}

fn decode_blob_header(bytes: &[u8]) -> Result<(&str, i32)> {
    let mut w = Wire::new(bytes);
    let mut kind = "";
    let mut size = 0i32;
    while let Some((field, wt)) = w.next_tag()? {
        match (field, wt) {
            (1, 2) => kind = std::str::from_utf8(w.bytes()?)?,
            (3, 0) => size = w.varint()? as i32,
            _ => w.skip(wt)?,
        }
    }
    Ok((kind, size))
}

fn decompress_blob_into<'a>(
    bytes: &[u8],
    decoder: &mut Decompress,
    buf: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    let mut w = Wire::new(bytes);
    let mut raw: Option<&[u8]> = None;
    let mut raw_size: Option<i32> = None;
    let mut zlib: Option<&[u8]> = None;
    let mut other_compression = false;
    while let Some((field, wt)) = w.next_tag()? {
        match (field, wt) {
            (1, 2) => raw = Some(w.bytes()?),
            (2, 0) => raw_size = Some(w.varint()? as i32),
            (3, 2) => zlib = Some(w.bytes()?),
            (4..=7, 2) => {
                let _ = w.bytes()?;
                other_compression = true;
            }
            _ => w.skip(wt)?,
        }
    }
    if other_compression {
        bail!("expected a raw or zlib-compressed PBF blob");
    }
    match (raw, zlib) {
        (Some(data), None) => {
            buf.clear();
            buf.extend_from_slice(data);
            Ok(buf.as_slice())
        }
        (None, Some(zlib)) => {
            let size = raw_size.context("missing raw_size")?;
            ensure!((0..=MAX_BLOB as i32).contains(&size), "invalid raw_size");
            let target = size as usize;
            buf.clear();
            buf.reserve(target + 1);
            decoder.reset(true);
            let status = decoder.decompress_vec(zlib, buf, FlushDecompress::Finish)?;
            ensure!(
                status == Status::StreamEnd
                    && decoder.total_out() == size as u64
                    && decoder.total_in() == zlib.len() as u64
                    && buf.len() == target,
                "incomplete zlib stream or PBF size mismatch"
            );
            Ok(buf.as_slice())
        }
        _ => bail!("expected a raw or zlib-compressed PBF blob"),
    }
}

fn parse_header(bytes: &[u8]) -> Result<Header> {
    let mut decoder = Decompress::new(true);
    let mut buf = Vec::new();
    let data = decompress_blob_into(bytes, &mut decoder, &mut buf)?;
    let mut w = Wire::new(data);
    let mut decoded = Header::default();
    while let Some((field, wt)) = w.next_tag()? {
        match (field, wt) {
            (4, 2) => decoded
                .required
                .push(std::str::from_utf8(w.bytes()?)?.to_owned()),
            (32, 0) => decoded.timestamp = Some(w.varint()?),
            (33, 0) => decoded.sequence = w.varint()?,
            _ => w.skip(wt)?,
        }
    }
    ensure!(
        decoded.required.iter().any(|s| s == "OsmSchema-V0.6"),
        "missing OsmSchema-V0.6"
    );
    for feature in &decoded.required {
        ensure!(
            matches!(feature.as_str(), "OsmSchema-V0.6" | "DenseNodes"),
            "unsupported required PBF feature {feature}"
        );
    }
    Ok(decoded)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    Header,
    Data,
    Other,
}

type IndexedFrame = (FrameKind, u64, u32, Vec<u8>);

fn read_indexed_frame(
    input: &mut impl BufRead,
    pos: &mut u64,
    hdr_buf: &mut Vec<u8>,
    mut blob_buf: Vec<u8>,
) -> Result<Option<IndexedFrame>> {
    if input.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut len_bytes = [0u8; 4];
    input.read_exact(&mut len_bytes)?;
    let hlen = u32::from_be_bytes(len_bytes) as usize;
    ensure!(
        (1..64 * 1024).contains(&hlen),
        "invalid PBF blob header size"
    );
    hdr_buf.resize(hlen, 0);
    input.read_exact(hdr_buf)?;
    let (kind_str, size) = decode_blob_header(hdr_buf)?;
    ensure!(
        (1..=(MAX_BLOB as i32)).contains(&size),
        "invalid PBF blob size"
    );
    let blob_offset = *pos + 4 + hlen as u64;
    let blob_len = size as u32;
    *pos = blob_offset + u64::from(blob_len);
    let kind = match kind_str {
        "OSMHeader" => FrameKind::Header,
        "OSMData" => FrameKind::Data,
        _ => FrameKind::Other,
    };
    blob_buf.resize(size as usize, 0);
    input.read_exact(&mut blob_buf)?;
    Ok(Some((kind, blob_offset, blob_len, blob_buf)))
}

// ---------------------------------------------------------------------------
// Per-block scratch, string-table tag cache, and shared wire-format parsers
// ---------------------------------------------------------------------------

/// Per-block string-table cache that encodes each unique PBF string as a GOL key
/// or value at most ONCE per block, eliminating repeated `FxHashMap` lookups,
/// UTF-8 checks, and `number()` parses across billions of tags.
struct BlockTagCache {
    key_spans: Vec<(u32, u32)>,
    val_spans: Vec<(u32, u32)>,
    key_bytes: Vec<u8>,
    val_bytes: Vec<u8>,
}

impl BlockTagCache {
    fn new() -> Self {
        Self {
            key_spans: Vec::new(),
            val_spans: Vec::new(),
            key_bytes: Vec::new(),
            val_bytes: Vec::new(),
        }
    }

    #[inline]
    fn reset(&mut self, n: usize) {
        self.key_spans.clear();
        self.key_spans.resize(n, (u32::MAX, 0));
        self.val_spans.clear();
        self.val_spans.resize(n, (u32::MAX, 0));
        self.key_bytes.clear();
        self.val_bytes.clear();
    }

    #[inline]
    fn append_cached(
        spans: &mut [(u32, u32)],
        buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
        idx: u32,
        raw_strings: &[&[u8]],
        encode: impl FnOnce(&mut Vec<u8>, &str),
    ) -> Result<()> {
        let slot = spans
            .get_mut(idx as usize)
            .context("undefined PBF string index")?;
        if slot.0 == u32::MAX {
            let s = str_at(raw_strings, idx)?;
            let start = buf.len() as u32;
            encode(buf, s);
            *slot = (start, buf.len() as u32 - start);
        }
        let (s, l) = *slot;
        out.extend_from_slice(&buf[s as usize..(s + l) as usize]);
        Ok(())
    }

    #[inline]
    fn append_tag(
        &mut self,
        out: &mut Vec<u8>,
        k_idx: u32,
        v_idx: u32,
        raw_strings: &[&[u8]],
        dict: &Dictionary,
    ) -> Result<()> {
        Self::append_cached(
            &mut self.key_spans,
            &mut self.key_bytes,
            out,
            k_idx,
            raw_strings,
            |b, s| encode_key_bytes(b, s, dict),
        )?;
        Self::append_cached(
            &mut self.val_spans,
            &mut self.val_bytes,
            out,
            v_idx,
            raw_strings,
            |b, s| encode_val_bytes(b, s, dict),
        )
    }
}

/// Separate DenseNodes fallback scratch so callers can split-borrow `scratch.dense`
/// cleanly alongside `scratch.cache` / `scratch.tag_cache` / `scratch.block_nodes`.
struct DenseScratch {
    ids: Vec<i64>,
    lats: Vec<i64>,
    lons: Vec<i64>,
    tags: Vec<i32>,
}

/// Reusable per-worker scratch buffers for zero-copy PBF decoding.
pub(super) struct DecodeScratch {
    cache: Vec<u32>,
    keys: Vec<u32>,
    vals: Vec<u32>,
    dense: DenseScratch,
    rel_roles: Vec<i32>,
    rel_refs: Vec<i64>,
    rel_types: Vec<i32>,
    block_nodes: Vec<RawNode>,
    block_key_counts: Vec<u32>,
    block_val_counts: Vec<u32>,
    tag_cache: BlockTagCache,
}

impl DecodeScratch {
    pub(super) fn new() -> Self {
        Self {
            cache: Vec::new(),
            keys: Vec::new(),
            vals: Vec::new(),
            dense: DenseScratch {
                ids: Vec::new(),
                lats: Vec::new(),
                lons: Vec::new(),
                tags: Vec::new(),
            },
            rel_roles: Vec::new(),
            rel_refs: Vec::new(),
            rel_types: Vec::new(),
            block_nodes: Vec::new(),
            block_key_counts: Vec::new(),
            block_val_counts: Vec::new(),
            tag_cache: BlockTagCache::new(),
        }
    }
}

#[inline]
fn advance(value: &mut i64, delta: i64) -> Result<i64> {
    *value = value.checked_add(delta).context("PBF delta overflow")?;
    Ok(*value)
}

#[inline]
fn str_at<'a>(raw_strings: &[&'a [u8]], idx: u32) -> Result<&'a str> {
    let bytes = *raw_strings
        .get(idx as usize)
        .context("undefined PBF string index")?;
    ensure!(bytes.len() <= 32767, "string exceeds GOL format limit");
    Ok(std::str::from_utf8(bytes)?)
}

#[inline]
fn intern_cached(
    raw_strings: &[&[u8]],
    cache: &mut [u32],
    index: u32,
    worker: &mut WorkerStage,
) -> Result<u32> {
    let idx = index as usize;
    let slot = cache.get_mut(idx).context("undefined PBF string index")?;
    if *slot != u32::MAX {
        return Ok(*slot);
    }
    let bytes = raw_strings[idx];
    ensure!(bytes.len() <= 32767, "string exceeds GOL format limit");
    let s = std::str::from_utf8(bytes)?;
    let id = worker.intern(s);
    *slot = id;
    Ok(id)
}

#[inline]
fn push_tags(
    raw_strings: &[&[u8]],
    cache: &mut [u32],
    keys: &[u32],
    vals: &[u32],
    worker: &mut WorkerStage,
) -> Result<(usize, u32)> {
    ensure!(keys.len() == vals.len(), "mismatched tag arrays");
    let start = worker.next_tag_offset();
    worker.tags.reserve(keys.len());
    for (&k, &v) in keys.iter().zip(vals) {
        let kid = intern_cached(raw_strings, cache, k, worker)?;
        let vid = intern_cached(raw_strings, cache, v, worker)?;
        worker.count(kid, true);
        worker.count(vid, false);
        worker.tags.push((kid, vid));
    }
    Ok((start, keys.len() as u32))
}

#[inline]
fn coordinate_general(v: i64, granularity: i64, offset: i64) -> Result<f64> {
    let n = v
        .checked_mul(granularity)
        .and_then(|v| v.checked_add(offset))
        .context("PBF coordinate overflow")?;
    Ok(n as f64 / 1e9)
}

struct PrimitiveBlock<'a> {
    raw_strings: Vec<&'a [u8]>,
    groups: Vec<&'a [u8]>,
    granularity: i64,
    lat_offset: i64,
    lon_offset: i64,
    std_coords: bool,
}

impl PrimitiveBlock<'_> {
    #[inline(always)]
    fn project_raw(
        &self,
        id: i64,
        lon_raw: i64,
        lat_raw: i64,
        mtable: &stage::MercTable,
    ) -> Result<(i32, i32)> {
        if self.std_coords {
            stage::project_std_raw(id, lon_raw, lat_raw, mtable)
        } else {
            let lon_deg = coordinate_general(lon_raw, self.granularity, self.lon_offset)?;
            let lat_deg = coordinate_general(lat_raw, self.granularity, self.lat_offset)?;
            stage::project_with_table(id, lon_deg, lat_deg, mtable)
        }
    }
}

fn parse_primitive_block(data: &[u8]) -> Result<PrimitiveBlock<'_>> {
    let mut w = Wire::new(data);
    let mut raw_strings: Vec<&[u8]> = Vec::new();
    let mut groups: Vec<&[u8]> = Vec::new();
    let mut has_table = false;
    let mut granularity: i32 = 100;
    let mut lat_offset: i64 = 0;
    let mut lon_offset: i64 = 0;

    while let Some((field, wt)) = w.next_tag()? {
        match (field, wt) {
            (1, 2) => {
                has_table = true;
                let mut tw = Wire::new(w.bytes()?);
                while let Some((tf, twt)) = tw.next_tag()? {
                    match (tf, twt) {
                        (1, 2) => raw_strings.push(tw.bytes()?),
                        _ => tw.skip(twt)?,
                    }
                }
            }
            (2, 2) => groups.push(w.bytes()?),
            (17, 0) => granularity = w.varint()? as i32,
            (19, 0) => lat_offset = w.varint()? as i64,
            (20, 0) => lon_offset = w.varint()? as i64,
            _ => w.skip(wt)?,
        }
    }

    let granularity = i64::from(granularity);
    ensure!(granularity > 0, "invalid coordinate granularity");
    ensure!(has_table, "missing PBF string table");
    let std_coords = granularity == 100 && lon_offset == 0 && lat_offset == 0;
    Ok(PrimitiveBlock {
        raw_strings,
        groups,
        granularity,
        lat_offset,
        lon_offset,
        std_coords,
    })
}

enum DenseNodesData<'a> {
    Packed {
        ids: &'a [u8],
        lats: &'a [u8],
        lons: &'a [u8],
        tags: &'a [u8],
    },
    Fallback,
}

fn parse_dense_nodes<'a>(
    bytes: &'a [u8],
    dense: &mut DenseScratch,
    need_ids: bool,
    need_coords: bool,
) -> Result<DenseNodesData<'a>> {
    let mut dw = Wire::new(bytes);
    let mut p_ids: Option<&[u8]> = None;
    let mut p_lats: Option<&[u8]> = None;
    let mut p_lons: Option<&[u8]> = None;
    let mut p_tags: Option<&[u8]> = None;
    let mut use_fallback = false;
    if need_ids {
        dense.ids.clear();
    }
    if need_coords {
        dense.lats.clear();
        dense.lons.clear();
    }
    dense.tags.clear();

    while let Some((df, dwt)) = dw.next_tag()? {
        match (df, dwt) {
            (1, 2) if need_ids && !use_fallback && p_ids.is_none() => p_ids = Some(dw.bytes()?),
            (8, 2) if need_coords && !use_fallback && p_lats.is_none() => {
                p_lats = Some(dw.bytes()?)
            }
            (9, 2) if need_coords && !use_fallback && p_lons.is_none() => {
                p_lons = Some(dw.bytes()?)
            }
            (10, 2) if !use_fallback && p_tags.is_none() => p_tags = Some(dw.bytes()?),
            (1, _) if need_ids => {
                ensure_dense_fallback(
                    &mut use_fallback,
                    dense,
                    &mut p_ids,
                    &mut p_lats,
                    &mut p_lons,
                    &mut p_tags,
                )?;
                match dwt {
                    0 => dense.ids.push(dw.sint64()?),
                    2 => decode_packed_sint64(dw.bytes()?, &mut dense.ids)?,
                    _ => dw.skip(dwt)?,
                }
            }
            (8, _) if need_coords => {
                ensure_dense_fallback(
                    &mut use_fallback,
                    dense,
                    &mut p_ids,
                    &mut p_lats,
                    &mut p_lons,
                    &mut p_tags,
                )?;
                match dwt {
                    0 => dense.lats.push(dw.sint64()?),
                    2 => decode_packed_sint64(dw.bytes()?, &mut dense.lats)?,
                    _ => dw.skip(dwt)?,
                }
            }
            (9, _) if need_coords => {
                ensure_dense_fallback(
                    &mut use_fallback,
                    dense,
                    &mut p_ids,
                    &mut p_lats,
                    &mut p_lons,
                    &mut p_tags,
                )?;
                match dwt {
                    0 => dense.lons.push(dw.sint64()?),
                    2 => decode_packed_sint64(dw.bytes()?, &mut dense.lons)?,
                    _ => dw.skip(dwt)?,
                }
            }
            (10, _) => {
                ensure_dense_fallback(
                    &mut use_fallback,
                    dense,
                    &mut p_ids,
                    &mut p_lats,
                    &mut p_lons,
                    &mut p_tags,
                )?;
                match dwt {
                    0 => dense.tags.push(dw.varint()? as i32),
                    2 => decode_packed_i32(dw.bytes()?, &mut dense.tags)?,
                    _ => dw.skip(dwt)?,
                }
            }
            _ => dw.skip(dwt)?,
        }
    }

    if !use_fallback {
        Ok(DenseNodesData::Packed {
            ids: p_ids.unwrap_or(&[]),
            lats: p_lats.unwrap_or(&[]),
            lons: p_lons.unwrap_or(&[]),
            tags: p_tags.unwrap_or(&[]),
        })
    } else {
        Ok(DenseNodesData::Fallback)
    }
}

#[cold]
fn ensure_dense_fallback(
    use_fallback: &mut bool,
    dense: &mut DenseScratch,
    p_ids: &mut Option<&[u8]>,
    p_lats: &mut Option<&[u8]>,
    p_lons: &mut Option<&[u8]>,
    p_tags: &mut Option<&[u8]>,
) -> Result<()> {
    if *use_fallback {
        return Ok(());
    }
    *use_fallback = true;
    if let Some(s) = p_ids.take() {
        decode_packed_sint64(s, &mut dense.ids)?;
    }
    if let Some(s) = p_lats.take() {
        decode_packed_sint64(s, &mut dense.lats)?;
    }
    if let Some(s) = p_lons.take() {
        decode_packed_sint64(s, &mut dense.lons)?;
    }
    if let Some(s) = p_tags.take() {
        decode_packed_i32(s, &mut dense.tags)?;
    }
    Ok(())
}

#[inline(always)]
fn push_block_node(
    block_nodes: &mut Vec<RawNode>,
    prev_node_id: &mut i64,
    nodes_sorted: &mut bool,
    id: i64,
    x: i32,
    y: i32,
) -> u32 {
    if id <= *prev_node_id {
        *nodes_sorted = false;
    }
    *prev_node_id = id;
    let local_idx = block_nodes.len() as u32;
    block_nodes.push(RawNode { id, x, y });
    local_idx
}

enum DenseTagCursor<'a, 'b> {
    Empty,
    Packed(&'b mut Wire<'a>),
    Slice(&'b [i32], &'b mut usize),
}

impl DenseTagCursor<'_, '_> {
    #[inline(always)]
    fn for_each(self, mut on_kv: impl FnMut(u32, u32) -> Result<()>) -> Result<bool> {
        let mut any = false;
        match self {
            DenseTagCursor::Empty => {}
            DenseTagCursor::Packed(kv_w) => loop {
                ensure!(!kv_w.is_empty(), "unterminated dense node tags");
                let k = kv_w.varint()? as i32;
                if k == 0 {
                    break;
                }
                ensure!(!kv_w.is_empty(), "missing dense value");
                let v = kv_w.varint()? as i32;
                on_kv(k as u32, v as u32)?;
                any = true;
            },
            DenseTagCursor::Slice(tags, kv_idx) => loop {
                let k = *tags.get(*kv_idx).context("unterminated dense node tags")?;
                *kv_idx += 1;
                if k == 0 {
                    break;
                }
                let v = *tags.get(*kv_idx).context("missing dense value")?;
                *kv_idx += 1;
                on_kv(k as u32, v as u32)?;
                any = true;
            },
        }
        Ok(any)
    }
}

/// Stream full DenseNodes (`id`, projected `(x, y)`, and per-node tag cursor),
/// appending each `RawNode` to `block_nodes` and updating sort order tracking.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn for_each_dense_node(
    data: DenseNodesData<'_>,
    dense: &DenseScratch,
    blk: &PrimitiveBlock<'_>,
    mtable: &stage::MercTable,
    block_nodes: &mut Vec<RawNode>,
    prev_node_id: &mut i64,
    nodes_sorted: &mut bool,
    mut on_node: impl FnMut(i64, u32, DenseTagCursor<'_, '_>) -> Result<()>,
) -> Result<()> {
    match data {
        DenseNodesData::Packed {
            ids,
            lats,
            lons,
            tags,
        } => {
            let mut id_w = Wire::new(ids);
            let mut lat_w = Wire::new(lats);
            let mut lon_w = Wire::new(lons);
            let mut kv_w = Wire::new(tags);
            let has_tags = !kv_w.is_empty();
            let (mut id, mut lon, mut lat) = (0i64, 0i64, 0i64);
            block_nodes.reserve(ids.len().min(8_000));

            while !id_w.is_empty() {
                ensure!(
                    !lon_w.is_empty() && !lat_w.is_empty(),
                    "mismatched dense node arrays"
                );
                let di = id_w.sint64()?;
                let dx = lon_w.sint64()?;
                let dy = lat_w.sint64()?;
                let raw_id = advance(&mut id, di)?;
                let lon_raw = advance(&mut lon, dx)?;
                let lat_raw = advance(&mut lat, dy)?;
                let (px, py) = blk.project_raw(raw_id, lon_raw, lat_raw, mtable)?;
                object_id(0, raw_id)?;
                let local_idx =
                    push_block_node(block_nodes, prev_node_id, nodes_sorted, raw_id, px, py);
                let cursor = if has_tags {
                    DenseTagCursor::Packed(&mut kv_w)
                } else {
                    DenseTagCursor::Empty
                };
                on_node(raw_id, local_idx, cursor)?;
            }
            ensure!(
                lon_w.is_empty() && lat_w.is_empty(),
                "mismatched dense node arrays"
            );
            ensure!(kv_w.is_empty(), "extra dense node tags");
        }
        DenseNodesData::Fallback => {
            ensure!(
                dense.ids.len() == dense.lons.len() && dense.ids.len() == dense.lats.len(),
                "mismatched dense node arrays"
            );
            block_nodes.reserve(dense.ids.len());
            let (mut id, mut lon, mut lat) = (0i64, 0i64, 0i64);
            let has_tags = !dense.tags.is_empty();
            let mut kv_idx = 0usize;
            for i in 0..dense.ids.len() {
                let raw_id = advance(&mut id, dense.ids[i])?;
                let lon_raw = advance(&mut lon, dense.lons[i])?;
                let lat_raw = advance(&mut lat, dense.lats[i])?;
                let (px, py) = blk.project_raw(raw_id, lon_raw, lat_raw, mtable)?;
                object_id(0, raw_id)?;
                let local_idx =
                    push_block_node(block_nodes, prev_node_id, nodes_sorted, raw_id, px, py);
                let cursor = if has_tags {
                    DenseTagCursor::Slice(&dense.tags, &mut kv_idx)
                } else {
                    DenseTagCursor::Empty
                };
                on_node(raw_id, local_idx, cursor)?;
            }
            ensure!(kv_idx == dense.tags.len(), "extra dense node tags");
        }
    }
    Ok(())
}

/// Stream only `(id, tag_cursor)` from DenseNodes (skipping coordinate decoding & projection).
#[inline(always)]
fn for_each_dense_node_tags(
    data: DenseNodesData<'_>,
    dense: &DenseScratch,
    mut on_node: impl FnMut(i64, DenseTagCursor<'_, '_>) -> Result<()>,
) -> Result<()> {
    match data {
        DenseNodesData::Packed { ids, tags, .. } => {
            if tags.is_empty() {
                return Ok(());
            }
            let mut id_w = Wire::new(ids);
            let mut kv_w = Wire::new(tags);
            let mut id = 0i64;
            while !id_w.is_empty() {
                let raw_id = advance(&mut id, id_w.sint64()?)?;
                on_node(raw_id, DenseTagCursor::Packed(&mut kv_w))?;
            }
            ensure!(kv_w.is_empty(), "extra dense node tags");
        }
        DenseNodesData::Fallback => {
            if dense.tags.is_empty() {
                return Ok(());
            }
            let mut id = 0i64;
            let mut kv_idx = 0usize;
            for &di in &dense.ids {
                let raw_id = advance(&mut id, di)?;
                on_node(raw_id, DenseTagCursor::Slice(&dense.tags, &mut kv_idx))?;
            }
            ensure!(kv_idx == dense.tags.len(), "extra dense node tags");
        }
    }
    Ok(())
}

/// Stream only `(k, v)` tag pairs from DenseNodes (skipping IDs and coordinates).
#[inline(always)]
fn for_each_dense_tag_pair(
    data: DenseNodesData<'_>,
    dense: &DenseScratch,
    mut on_kv: impl FnMut(u32, u32) -> Result<()>,
) -> Result<()> {
    match data {
        DenseNodesData::Packed { tags, .. } => {
            let mut kv_w = Wire::new(tags);
            while !kv_w.is_empty() {
                let k = kv_w.varint()? as i32;
                if k == 0 {
                    continue;
                }
                ensure!(!kv_w.is_empty(), "missing dense value");
                let v = kv_w.varint()? as i32;
                on_kv(k as u32, v as u32)?;
            }
        }
        DenseNodesData::Fallback => {
            let mut kv_idx = 0usize;
            while kv_idx < dense.tags.len() {
                let k = dense.tags[kv_idx];
                kv_idx += 1;
                if k == 0 {
                    continue;
                }
                let v = *dense.tags.get(kv_idx).context("missing dense value")?;
                kv_idx += 1;
                on_kv(k as u32, v as u32)?;
            }
        }
    }
    Ok(())
}

fn parse_simple_node_fields(
    bytes: &[u8],
    keys: &mut Vec<u32>,
    vals: &mut Vec<u32>,
    need_coords: bool,
) -> Result<(i64, Option<i64>, Option<i64>)> {
    let mut nw = Wire::new(bytes);
    let mut id = 0i64;
    let mut lat: Option<i64> = None;
    let mut lon: Option<i64> = None;
    keys.clear();
    vals.clear();
    while let Some((nf, nwt)) = nw.next_tag()? {
        match (nf, nwt) {
            (1, 0) => id = nw.sint64()?,
            (2, 0) => keys.push(nw.varint()? as u32),
            (2, 2) => decode_packed_u32(nw.bytes()?, keys)?,
            (3, 0) => vals.push(nw.varint()? as u32),
            (3, 2) => decode_packed_u32(nw.bytes()?, vals)?,
            (8, 0) if need_coords => lat = Some(nw.sint64()?),
            (9, 0) if need_coords => lon = Some(nw.sint64()?),
            _ => nw.skip(nwt)?,
        }
    }
    ensure!(keys.len() == vals.len(), "mismatched tag arrays");
    Ok((id, lon, lat))
}

fn parse_way_fields(
    bytes: &[u8],
    keys: &mut Vec<u32>,
    vals: &mut Vec<u32>,
    out_refs: &mut Vec<i64>,
) -> Result<(i64, usize, u32)> {
    let mut ww = Wire::new(bytes);
    let mut id = 0i64;
    keys.clear();
    vals.clear();
    let ref_start = out_refs.len();
    let mut nid = 0i64;
    while let Some((wf, wwt)) = ww.next_tag()? {
        match (wf, wwt) {
            (1, 0) => id = ww.varint()? as i64,
            (2, 0) => keys.push(ww.varint()? as u32),
            (2, 2) => decode_packed_u32(ww.bytes()?, keys)?,
            (3, 0) => vals.push(ww.varint()? as u32),
            (3, 2) => decode_packed_u32(ww.bytes()?, vals)?,
            (8, 0) => {
                let n = advance(&mut nid, ww.sint64()?)?;
                object_id(0, n)?;
                out_refs.push(n);
            }
            (8, 2) => {
                let mut rw = Wire::new(ww.bytes()?);
                while !rw.is_empty() {
                    let n = advance(&mut nid, rw.sint64()?)?;
                    object_id(0, n)?;
                    out_refs.push(n);
                }
            }
            _ => ww.skip(wwt)?,
        }
    }
    ensure!(keys.len() == vals.len(), "mismatched tag arrays");
    object_id(1, id)?;
    let ref_len = (out_refs.len() - ref_start) as u32;
    Ok((id, ref_start, ref_len))
}

fn parse_relation_fields(bytes: &[u8], scratch: &mut DecodeScratch) -> Result<i64> {
    let mut rw = Wire::new(bytes);
    let mut id = 0i64;
    scratch.keys.clear();
    scratch.vals.clear();
    scratch.rel_roles.clear();
    scratch.rel_refs.clear();
    scratch.rel_types.clear();
    while let Some((rf, rwt)) = rw.next_tag()? {
        match (rf, rwt) {
            (1, 0) => id = rw.varint()? as i64,
            (2, 0) => scratch.keys.push(rw.varint()? as u32),
            (2, 2) => decode_packed_u32(rw.bytes()?, &mut scratch.keys)?,
            (3, 0) => scratch.vals.push(rw.varint()? as u32),
            (3, 2) => decode_packed_u32(rw.bytes()?, &mut scratch.vals)?,
            (8, 0) => scratch.rel_roles.push(rw.varint()? as i32),
            (8, 2) => decode_packed_i32(rw.bytes()?, &mut scratch.rel_roles)?,
            (9, 0) => scratch.rel_refs.push(rw.sint64()?),
            (9, 2) => decode_packed_sint64(rw.bytes()?, &mut scratch.rel_refs)?,
            (10, 0) => scratch.rel_types.push(rw.varint()? as i32),
            (10, 2) => decode_packed_i32(rw.bytes()?, &mut scratch.rel_types)?,
            _ => rw.skip(rwt)?,
        }
    }
    ensure!(
        scratch.keys.len() == scratch.vals.len(),
        "mismatched tag arrays"
    );
    ensure!(
        scratch.rel_refs.len() == scratch.rel_types.len()
            && scratch.rel_refs.len() == scratch.rel_roles.len(),
        "mismatched relation member arrays"
    );
    object_id(2, id)?;
    Ok(id)
}

fn decode_ext_relation_into(
    bytes: &[u8],
    raw_strings: &[&[u8]],
    dict: &Dictionary,
    scratch: &mut DecodeScratch,
    out: &mut ExtRelChunk,
) -> Result<()> {
    let id = parse_relation_fields(bytes, scratch)?;
    let tag_start = out.tag_bytes.len();
    for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
        scratch
            .tag_cache
            .append_tag(&mut out.tag_bytes, k, v, raw_strings, dict)?;
    }
    let tag_len = (out.tag_bytes.len() - tag_start) as u32;

    let mem_start = out.members.len();
    let mem_len = scratch.rel_refs.len() as u32;
    out.members.reserve(scratch.rel_refs.len());
    let mut mid = 0i64;
    for i in 0..scratch.rel_refs.len() {
        let kind = scratch.rel_types[i];
        ensure!((0..=2).contains(&kind), "invalid member type");
        let child_id = advance(&mut mid, scratch.rel_refs[i])?;
        object_id(i64::from(kind), child_id)?;
        let role_s = str_at(raw_strings, scratch.rel_roles[i] as u32)?;
        let (role_code_or_off, local_role_len) = if let Some(c) = dict.code(role_s) {
            (u32::from(c), 0u16)
        } else {
            let off = out.local_role_bytes.len() as u32;
            out.local_role_bytes.extend_from_slice(role_s.as_bytes());
            (off | 0x8000_0000, role_s.len() as u16)
        };
        out.members.push(ExtRawMember {
            child_id,
            role_code_or_off,
            local_role_len,
            kind: kind as u8,
        });
    }
    out.rels.push(ExtRawRelation {
        id,
        tag_start,
        tag_len,
        mem_start,
        mem_len,
    });
    Ok(())
}

/// Count keys (field 2), values (field 3), and optionally relation roles (field 8)
/// directly from protobuf wire bytes without allocating intermediate Vecs.
fn count_entity_tags(
    bytes: &[u8],
    key_counts: &mut [u32],
    val_counts: &mut [u32],
    check_object_kind: Option<i64>,
    count_roles: bool,
) -> Result<()> {
    let mut w = Wire::new(bytes);
    let mut id = 0i64;
    let mut kcnt = 0usize;
    let mut vcnt = 0usize;
    while let Some((f, wt)) = w.next_tag()? {
        match (f, wt) {
            (1, 0) if check_object_kind.is_some() => id = w.varint()? as i64,
            (2, 0) => {
                let k = w.varint()? as usize;
                *key_counts
                    .get_mut(k)
                    .context("undefined PBF string index")? += 1;
                kcnt += 1;
            }
            (2, 2) => {
                let mut kw = Wire::new(w.bytes()?);
                while !kw.is_empty() {
                    let k = kw.varint()? as usize;
                    *key_counts
                        .get_mut(k)
                        .context("undefined PBF string index")? += 1;
                    kcnt += 1;
                }
            }
            (3, 0) => {
                let v = w.varint()? as usize;
                *val_counts
                    .get_mut(v)
                    .context("undefined PBF string index")? += 1;
                vcnt += 1;
            }
            (3, 2) => {
                let mut vw = Wire::new(w.bytes()?);
                while !vw.is_empty() {
                    let v = vw.varint()? as usize;
                    *val_counts
                        .get_mut(v)
                        .context("undefined PBF string index")? += 1;
                    vcnt += 1;
                }
            }
            (8, 0) if count_roles => {
                let role = w.varint()? as i32 as usize;
                *val_counts
                    .get_mut(role)
                    .context("undefined PBF string index")? += 1;
            }
            (8, 2) if count_roles => {
                let mut row = Wire::new(w.bytes()?);
                while !row.is_empty() {
                    let role = row.varint()? as i32 as usize;
                    *val_counts
                        .get_mut(role)
                        .context("undefined PBF string index")? += 1;
                }
            }
            _ => w.skip(wt)?,
        }
    }
    ensure!(kcnt == vcnt, "mismatched tag arrays");
    if let Some(kind) = check_object_kind {
        object_id(kind, id)?;
    }
    Ok(())
}

fn flush_block_string_counts(
    raw_strings: &[&[u8]],
    key_counts: &[u32],
    val_counts: &[u32],
    counter: &mut BoundedDictCounter,
) -> Result<()> {
    for (idx, (&kc, &vc)) in key_counts.iter().zip(val_counts).enumerate() {
        if kc == 0 && vc == 0 {
            continue;
        }
        let s = str_at(raw_strings, idx as u32)?;
        counter.observe_counts(s, u64::from(kc), u64::from(vc));
    }
    Ok(())
}

fn observe_block_nodes(
    nodes: &[RawNode],
    xy_bloom: &XyBloomFilter,
    spatial_samples: &mut FxHashMap<u32, u64>,
) {
    if nodes.is_empty() {
        return;
    }
    for n in nodes {
        xy_bloom.observe(n.x, n.y);
    }
    for n in nodes.iter().step_by(256) {
        let k10 = cell([n.x, n.y, n.x, n.y]) >> 4;
        *spatial_samples.entry(k10).or_insert(0) += 1;
    }
}

/// Evaluate `area_way_encoded` for a way whose tags are NOT being retained (`keep_tags == false`).
#[inline]
fn eval_way_area_if_closed(
    ref_len: u32,
    refs: &[i64],
    ref_start: usize,
    raw_strings: &[&[u8]],
    dict: &Dictionary,
    scratch: &mut DecodeScratch,
    tmp_tags: &mut Vec<u8>,
) -> Result<bool> {
    let is_closed = ref_len >= 4 && refs[ref_start] == refs[refs.len() - 1];
    if !is_closed || scratch.keys.is_empty() {
        return Ok(false);
    }
    let start = tmp_tags.len();
    for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
        scratch
            .tag_cache
            .append_tag(tmp_tags, k, v, raw_strings, dict)?;
    }
    let area = tmp_tags.len() > start && area_way_encoded(&tmp_tags[start..], dict);
    tmp_tags.truncate(start);
    Ok(area)
}

// ---------------------------------------------------------------------------
// Unified Parallel PBF Block Streaming Driver
// ---------------------------------------------------------------------------

/// Lock-free-on-fast-path sliding window bounding `queued_seq - consumed_seq`
/// so a slow straggler worker cannot grow an ordered consumer's `BTreeMap`
/// without bound.
struct SeqWindow {
    consumed: AtomicUsize,
    waiting: AtomicUsize,
    max_ahead: usize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl SeqWindow {
    fn new(max_ahead: usize) -> Self {
        Self {
            consumed: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            max_ahead: max_ahead.max(1),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline]
    fn wait_for_slot(&self, seq: usize, cancelled: &AtomicBool) {
        if seq.saturating_sub(self.consumed.load(Ordering::Acquire)) < self.max_ahead
            || cancelled.load(Ordering::Relaxed)
        {
            return;
        }
        self.waiting.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.mu.lock().unwrap();
        while seq.saturating_sub(self.consumed.load(Ordering::Acquire)) >= self.max_ahead
            && !cancelled.load(Ordering::Relaxed)
        {
            let (g, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(10))
                .unwrap();
            guard = g;
        }
        drop(guard);
        self.waiting.fetch_sub(1, Ordering::AcqRel);
    }

    #[inline]
    fn advance(&self, next_seq: usize) {
        self.consumed.store(next_seq, Ordering::Release);
        if self.waiting.load(Ordering::Acquire) > 0 {
            let _g = self.mu.lock().unwrap();
            self.cv.notify_all();
        }
    }

    fn wake_all(&self) {
        let _g = self.mu.lock().unwrap();
        self.cv.notify_all();
    }
}

/// RAII guard that sets `cancelled` (and wakes any `SeqWindow` waiter) if a
/// worker or consumer thread unwinds via panic.
struct CancelOnDrop<'a> {
    cancelled: &'a AtomicBool,
    seq_window: Option<&'a SeqWindow>,
    armed: bool,
}

impl<'a> CancelOnDrop<'a> {
    fn new(cancelled: &'a AtomicBool, seq_window: Option<&'a SeqWindow>) -> Self {
        Self {
            cancelled,
            seq_window,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.cancelled.store(true, Ordering::Relaxed);
            if let Some(win) = self.seq_window {
                win.wake_all();
            }
        }
    }
}

struct StreamConfig<'a> {
    workers: usize,
    frame_batch: usize,
    evict_file: Option<&'a File>,
    progress_label: Option<&'a str>,
    seq_window: Option<&'a SeqWindow>,
}

#[inline]
fn maybe_evict_and_log(
    cfg: &StreamConfig<'_>,
    pos: u64,
    seq: usize,
    last_evicted: &mut u64,
    log_progress: bool,
) {
    if let Some(evict_file) = cfg.evict_file
        && pos.saturating_sub(*last_evicted) >= 128 * 1024 * 1024
    {
        advise_dontneed(evict_file, *last_evicted, pos - *last_evicted);
        *last_evicted = pos;
    }
    if log_progress && seq > 0 && seq.is_multiple_of(200_000) {
        eprintln!(
            "  {}: queued {seq} PBF blocks ({:.1} GiB read)",
            cfg.progress_label.unwrap(),
            pos as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}

/// Stream a PBF `BufRead` source through `workers` parallel decompressor/decoder threads
/// with buffer recycling, optional page-cache eviction, and cooperative cancellation.
/// Runs completely lock- and channel-free when `cfg.workers <= 1`.
fn stream_pbf_blocks<S, R, Init, Decode, Finish>(
    input: &mut impl BufRead,
    cfg: StreamConfig<'_>,
    cancelled: &AtomicBool,
    init_worker: Init,
    decode_block: Decode,
    finish_worker: Finish,
) -> Result<(Header, Vec<R>)>
where
    S: Send,
    R: Send,
    Init: Fn() -> S + Sync,
    Decode: Fn(&mut S, usize, u64, u32, &[u8], &mut DecodeScratch) -> Result<bool> + Sync,
    Finish: Fn(S) -> Result<R> + Sync,
{
    let mut header: Option<Header> = None;
    let mut pos = 0u64;
    let mut last_evicted = 0u64;
    let log_progress = cfg.progress_label.is_some() && show_progress();

    if cfg.workers <= 1 {
        let mut state = init_worker();
        let mut decoder = Decompress::new(true);
        let mut buf = Vec::new();
        let mut hdr_buf = Vec::with_capacity(64);
        let mut frame_buf = Vec::new();
        let mut scratch = DecodeScratch::new();
        let mut seq = 0usize;
        while !cancelled.load(Ordering::Relaxed) {
            let Some((kind, off, len, bytes)) =
                read_indexed_frame(input, &mut pos, &mut hdr_buf, frame_buf)?
            else {
                break;
            };
            match kind {
                FrameKind::Header => {
                    ensure!(header.is_none(), "duplicate OSMHeader");
                    header = Some(parse_header(&bytes)?);
                }
                FrameKind::Data => {
                    ensure!(header.is_some(), "OSMData before OSMHeader");
                    let data = decompress_blob_into(&bytes, &mut decoder, &mut buf)?;
                    let keep_going = decode_block(&mut state, seq, off, len, data, &mut scratch)?;
                    seq += 1;
                    maybe_evict_and_log(&cfg, pos, seq, &mut last_evicted, log_progress);
                    if !keep_going {
                        cancelled.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                FrameKind::Other => {}
            }
            frame_buf = bytes;
        }
        let out = finish_worker(state)?;
        let header = header.context("missing OSMHeader")?;
        return Ok((header, vec![out]));
    }

    type FrameJob = (usize, u64, u32, Vec<u8>);
    let frame_batch = cfg.frame_batch.max(1);
    let capacity = cfg.workers * 2;
    let (raw_tx, raw_rx) = mpsc::sync_channel::<Vec<FrameJob>>(capacity);
    let (recycle_tx, recycle_rx) =
        mpsc::sync_channel::<Vec<u8>>(capacity * frame_batch + cfg.workers * 2);
    let raw_rx = Arc::new(Mutex::new(raw_rx));

    let outputs: Vec<R> = std::thread::scope(|scope| -> Result<Vec<R>> {
        let mut handles = Vec::with_capacity(cfg.workers);
        for _ in 0..cfg.workers {
            let raw_rx = Arc::clone(&raw_rx);
            let recycle_tx = recycle_tx.clone();
            let init_worker = &init_worker;
            let decode_block = &decode_block;
            let finish_worker = &finish_worker;
            let seq_window = cfg.seq_window;
            handles.push(scope.spawn(move || -> Result<R> {
                let mut panic_guard = CancelOnDrop::new(cancelled, seq_window);
                let mut state = init_worker();
                let mut decoder = Decompress::new(true);
                let mut buf = Vec::new();
                let mut scratch = DecodeScratch::new();
                'outer: loop {
                    if cancelled.load(Ordering::Relaxed) {
                        break;
                    }
                    let batch = {
                        let Ok(rx) = raw_rx.lock() else { break };
                        rx.recv()
                    };
                    let Ok(jobs) = batch else { break };
                    for (seq, off, len, bytes) in jobs {
                        if cancelled.load(Ordering::Relaxed) {
                            break 'outer;
                        }
                        let res =
                            decompress_blob_into(&bytes, &mut decoder, &mut buf).and_then(|data| {
                                decode_block(&mut state, seq, off, len, data, &mut scratch)
                            });
                        if bytes.capacity() <= 2 * 1024 * 1024 {
                            let _ = recycle_tx.try_send(bytes);
                        }
                        match res {
                            Ok(true) => {}
                            Ok(false) => {
                                cancelled.store(true, Ordering::Relaxed);
                                if let Some(win) = seq_window {
                                    win.wake_all();
                                }
                                break 'outer;
                            }
                            Err(err) => {
                                cancelled.store(true, Ordering::Relaxed);
                                if let Some(win) = seq_window {
                                    win.wake_all();
                                }
                                panic_guard.disarm();
                                return Err(err);
                            }
                        }
                    }
                }
                let out = finish_worker(state)?;
                panic_guard.disarm();
                Ok(out)
            }));
        }
        // Only workers own the receiver while the producer is sending so worker exit
        // wakes a producer blocked on a full queue.
        drop(raw_rx);
        drop(recycle_tx);

        let mut seq = 0usize;
        let mut hdr_buf = Vec::with_capacity(64);
        let mut pending_batch: Vec<FrameJob> = Vec::with_capacity(frame_batch);
        let read_res = (|| -> Result<()> {
            loop {
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                if let Some(win) = cfg.seq_window {
                    win.wait_for_slot(seq, cancelled);
                    if cancelled.load(Ordering::Relaxed) {
                        break;
                    }
                }
                let buf = recycle_rx.try_recv().unwrap_or_default();
                let Some((kind, off, len, bytes)) =
                    read_indexed_frame(input, &mut pos, &mut hdr_buf, buf)?
                else {
                    break;
                };
                match kind {
                    FrameKind::Header => {
                        ensure!(header.is_none(), "duplicate OSMHeader");
                        header = Some(parse_header(&bytes)?);
                    }
                    FrameKind::Data => {
                        ensure!(header.is_some(), "OSMData before OSMHeader");
                        if cancelled.load(Ordering::Relaxed) {
                            break;
                        }
                        pending_batch.push((seq, off, len, bytes));
                        seq += 1;
                        maybe_evict_and_log(&cfg, pos, seq, &mut last_evicted, log_progress);
                        if pending_batch.len() >= frame_batch {
                            let send_batch = std::mem::replace(
                                &mut pending_batch,
                                Vec::with_capacity(frame_batch),
                            );
                            if raw_tx.send(send_batch).is_err() {
                                break;
                            }
                        }
                    }
                    FrameKind::Other => {}
                }
            }
            if !pending_batch.is_empty() && !cancelled.load(Ordering::Relaxed) {
                let _ = raw_tx.send(pending_batch);
            }
            Ok(())
        })();
        drop(raw_tx);

        let mut outs = Vec::with_capacity(cfg.workers);
        let mut worker_err = None;
        for h in handles {
            match h.join() {
                Ok(Ok(out)) => outs.push(out),
                Ok(Err(err)) => {
                    if worker_err.is_none() {
                        worker_err = Some(err);
                    }
                }
                Err(_) => {
                    if worker_err.is_none() {
                        worker_err = Some(anyhow::anyhow!("PBF decoder worker panicked"));
                    }
                }
            }
        }
        read_res?;
        if let Some(err) = worker_err {
            return Err(err);
        }
        Ok(outs)
    })?;

    let header = header.context("missing OSMHeader")?;
    Ok((header, outputs))
}

// ---------------------------------------------------------------------------
// In-Memory / Single-Pass PBF Reader (`read`)
// ---------------------------------------------------------------------------

fn decode_block_into(
    data: &[u8],
    seq: usize,
    worker: &mut WorkerStage,
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let blk = parse_primitive_block(data)?;
    scratch.cache.clear();
    scratch.cache.resize(blk.raw_strings.len(), u32::MAX);
    scratch.block_nodes.clear();

    let mut prev_node_id = i64::MIN;
    let mut nodes_sorted = true;
    let mtable = stage::merc_table();

    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            match (gfield, gwt) {
                (1, 2) => {
                    let (id, lon, lat) = parse_simple_node_fields(
                        gw.bytes()?,
                        &mut scratch.keys,
                        &mut scratch.vals,
                        true,
                    )?;
                    let (x, y) = blk.project_raw(
                        id,
                        lon.context("missing longitude")?,
                        lat.context("missing latitude")?,
                        mtable,
                    )?;
                    object_id(0, id)?;
                    push_block_node(
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        id,
                        x,
                        y,
                    );
                    if !scratch.keys.is_empty() {
                        let (tag_start, tag_len) = push_tags(
                            &blk.raw_strings,
                            &mut scratch.cache,
                            &scratch.keys,
                            &scratch.vals,
                            worker,
                        )?;
                        if tag_len > 0 {
                            worker.tagged_nodes.push(RawTaggedNode {
                                id,
                                tag_start,
                                tag_len,
                            });
                        }
                    }
                }
                (2, 2) => {
                    let dense_data =
                        parse_dense_nodes(gw.bytes()?, &mut scratch.dense, true, true)?;
                    let raw_strings = &blk.raw_strings;
                    let cache = &mut scratch.cache;
                    for_each_dense_node(
                        dense_data,
                        &scratch.dense,
                        &blk,
                        mtable,
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        |raw_id, _, tags| {
                            let tag_start = worker.next_tag_offset();
                            tags.for_each(|k, v| {
                                let kid = intern_cached(raw_strings, cache, k, worker)?;
                                let vid = intern_cached(raw_strings, cache, v, worker)?;
                                worker.count(kid, true);
                                worker.count(vid, false);
                                worker.tags.push((kid, vid));
                                Ok(())
                            })?;
                            let tag_len = (worker.next_tag_offset() - tag_start) as u32;
                            if tag_len > 0 {
                                worker.tagged_nodes.push(RawTaggedNode {
                                    id: raw_id,
                                    tag_start,
                                    tag_len,
                                });
                            }
                            Ok(())
                        },
                    )?;
                }
                (3, 2) => {
                    let (id, ref_start, ref_len) = parse_way_fields(
                        gw.bytes()?,
                        &mut scratch.keys,
                        &mut scratch.vals,
                        &mut worker.way_refs,
                    )?;
                    let (tag_start, tag_len) = if scratch.keys.is_empty() {
                        (0, 0)
                    } else {
                        push_tags(
                            &blk.raw_strings,
                            &mut scratch.cache,
                            &scratch.keys,
                            &scratch.vals,
                            worker,
                        )?
                    };
                    worker.ways.push(RawWay {
                        id,
                        tag_start,
                        ref_start,
                        tag_len,
                        ref_len,
                    });
                }
                (4, 2) => {
                    let id = parse_relation_fields(gw.bytes()?, scratch)?;
                    let (tag_start, tag_len) = if scratch.keys.is_empty() {
                        (0, 0)
                    } else {
                        push_tags(
                            &blk.raw_strings,
                            &mut scratch.cache,
                            &scratch.keys,
                            &scratch.vals,
                            worker,
                        )?
                    };
                    let mem_start = worker.rel_members.len();
                    let mem_len = scratch.rel_refs.len() as u32;
                    worker.rel_members.reserve(scratch.rel_refs.len());
                    let mut mid = 0i64;
                    for i in 0..scratch.rel_refs.len() {
                        let kind = scratch.rel_types[i];
                        ensure!((0..=2).contains(&kind), "invalid member type");
                        let child_id = advance(&mut mid, scratch.rel_refs[i])?;
                        object_id(i64::from(kind), child_id)?;
                        let role_id = intern_cached(
                            &blk.raw_strings,
                            &mut scratch.cache,
                            scratch.rel_roles[i] as u32,
                            worker,
                        )?;
                        worker.count(role_id, false);
                        worker.rel_members.push(RawMember {
                            child_id,
                            role: role_id,
                            kind: kind as u8,
                        });
                    }
                    worker.relations.push(RawRelation {
                        id,
                        tag_start,
                        mem_start,
                        tag_len,
                        mem_len,
                    });
                }
                _ => gw.skip(gwt)?,
            }
        }
    }

    if !scratch.block_nodes.is_empty() {
        let chunk = std::mem::take(&mut scratch.block_nodes);
        worker.node_chunks.push((seq, nodes_sorted, chunk));
    }
    Ok(())
}

pub(super) fn read(mut input: impl BufRead, budget: &MemoryBudget) -> Result<(Header, RawStage)> {
    let workers = budget.max_workers(worker_count().min(32));
    let cancelled = AtomicBool::new(false);
    let (header, worker_stages) = stream_pbf_blocks(
        &mut input,
        StreamConfig {
            workers,
            frame_batch: 1,
            evict_file: None,
            progress_label: None,
            seq_window: None,
        },
        &cancelled,
        WorkerStage::new,
        |worker, seq, _off, _len, data, scratch| {
            decode_block_into(data, seq, worker, scratch)?;
            worker.check_budget(budget)?;
            Ok(true)
        },
        Ok,
    )?;
    Ok((header, RawStage::from_workers(worker_stages)))
}

// ---------------------------------------------------------------------------
// Two-Pass Indexed PBF Scanner & Targeted Pass-2 Decoders (Bounded-RAM builds)
// ---------------------------------------------------------------------------

pub(super) const BLOCK_HAS_TAGGED_NODES: u8 = 1 << 0;
pub(super) const BLOCK_HAS_WAYS: u8 = 1 << 1;
pub(super) const BLOCK_HAS_RELATIONS: u8 = 1 << 2;

#[derive(Clone, Copy)]
pub(super) struct PbfBlockLoc {
    pub seq: usize,
    pub offset: u64,
    pub len: u32,
    pub flags: u8,
}

#[derive(Clone, Copy)]
pub(super) struct ExtRawWay {
    pub id: i64,
    pub tag_start: usize,
    pub tag_len: u32,
    pub ref_start: usize,
    pub ref_len: u32,
    pub is_area_if_closed: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ExtRawRelation {
    pub id: i64,
    pub tag_start: usize,
    pub tag_len: u32,
    pub mem_start: usize,
    pub mem_len: u32,
}

#[derive(Clone, Copy)]
pub(super) struct ExtRawMember {
    pub child_id: i64,
    /// If bit 31 is 0: global dictionary code (`role & 0x7fff`).
    /// If bit 31 is 1: offset into local role bytes (`role & 0x7fff_ffff`), with length in `local_role_len`.
    pub role_code_or_off: u32,
    pub local_role_len: u16,
    pub kind: u8,
}

pub(super) struct ExtRelChunk {
    pub rels: Vec<ExtRawRelation>,
    pub members: Vec<ExtRawMember>,
    pub tag_bytes: Vec<u8>,
    pub local_role_bytes: Vec<u8>,
}

impl ExtRelChunk {
    pub(super) fn new() -> Self {
        Self {
            rels: Vec::new(),
            members: Vec::new(),
            tag_bytes: Vec::new(),
            local_role_bytes: Vec::new(),
        }
    }
}

fn scan_block_pass1(
    data: &[u8],
    counter: &mut BoundedDictCounter,
    spatial_samples: &mut FxHashMap<u32, u64>,
    xy_bloom: &XyBloomFilter,
    scratch: &mut DecodeScratch,
) -> Result<(u8, bool, Vec<RawNode>)> {
    let blk = parse_primitive_block(data)?;
    scratch.block_nodes.clear();
    let mut prev_node_id = i64::MIN;
    let mut nodes_sorted = true;
    let mut block_flags = 0u8;
    let mtable = stage::merc_table();

    // Count per-block string uses locally first (reused Vecs of u32s) so we only
    // touch the global `BoundedDictCounter` HashMap ONCE per unique string per block!
    scratch.block_key_counts.clear();
    scratch.block_key_counts.resize(blk.raw_strings.len(), 0);
    scratch.block_val_counts.clear();
    scratch.block_val_counts.resize(blk.raw_strings.len(), 0);

    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            match (gfield, gwt) {
                (1, 2) => {
                    let (id, lon, lat) = parse_simple_node_fields(
                        gw.bytes()?,
                        &mut scratch.keys,
                        &mut scratch.vals,
                        true,
                    )?;
                    let (x, y) = blk.project_raw(
                        id,
                        lon.context("missing longitude")?,
                        lat.context("missing latitude")?,
                        mtable,
                    )?;
                    object_id(0, id)?;
                    push_block_node(
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        id,
                        x,
                        y,
                    );
                    if !scratch.keys.is_empty() {
                        block_flags |= BLOCK_HAS_TAGGED_NODES;
                        for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
                            *scratch
                                .block_key_counts
                                .get_mut(k as usize)
                                .context("undefined PBF string index")? += 1;
                            *scratch
                                .block_val_counts
                                .get_mut(v as usize)
                                .context("undefined PBF string index")? += 1;
                        }
                    }
                }
                (2, 2) => {
                    let dense_data =
                        parse_dense_nodes(gw.bytes()?, &mut scratch.dense, true, true)?;
                    let key_counts = &mut scratch.block_key_counts;
                    let val_counts = &mut scratch.block_val_counts;
                    for_each_dense_node(
                        dense_data,
                        &scratch.dense,
                        &blk,
                        mtable,
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        |_, _, tags| {
                            if tags.for_each(|k, v| {
                                *key_counts
                                    .get_mut(k as usize)
                                    .context("undefined PBF string index")? += 1;
                                *val_counts
                                    .get_mut(v as usize)
                                    .context("undefined PBF string index")? += 1;
                                Ok(())
                            })? {
                                block_flags |= BLOCK_HAS_TAGGED_NODES;
                            }
                            Ok(())
                        },
                    )?;
                }
                (3, 2) => {
                    block_flags |= BLOCK_HAS_WAYS;
                    count_entity_tags(
                        gw.bytes()?,
                        &mut scratch.block_key_counts,
                        &mut scratch.block_val_counts,
                        Some(1),
                        false,
                    )?;
                }
                (4, 2) => {
                    block_flags |= BLOCK_HAS_RELATIONS;
                    count_entity_tags(
                        gw.bytes()?,
                        &mut scratch.block_key_counts,
                        &mut scratch.block_val_counts,
                        Some(2),
                        true,
                    )?;
                }
                _ => gw.skip(gwt)?,
            }
        }
    }

    flush_block_string_counts(
        &blk.raw_strings,
        &scratch.block_key_counts,
        &scratch.block_val_counts,
        counter,
    )?;

    let nodes = std::mem::take(&mut scratch.block_nodes);
    observe_block_nodes(&nodes, xy_bloom, spatial_samples);
    Ok((block_flags, nodes_sorted, nodes))
}

pub(super) type Pass1Output = (
    Header,
    Dictionary,
    CompactNodeStore,
    Vec<PbfBlockLoc>,
    (AtomicBitSet, u64),
);

/// Pass 1 of the bounded-RAM two-pass PBF reader:
/// Scans the seekable `.osm.pbf` file once in parallel to build:
///   1. `Header`
///   2. Final 32K `Dictionary` (via bounded-RAM `BoundedDictCounter`, zero global `StringPool`)
///   3. `CompactNodeStore` (~5.5 B/node delta-encoded in parallel across all workers!)
///   4. Compact `Vec<PbfBlockLoc>` index for Pass 2 targeted reads (zero raw way/ref/tag spills!)
///   5. Fused Stage 2 `(x, y)` duplicate Bloom filter (`dup1`, `bitset_mask`)
pub(super) fn pass1_scan_and_nodes(
    file: &mut File,
    budget: &MemoryBudget,
    options: BuildOptions,
) -> Result<Pass1Output> {
    file.seek(SeekFrom::Start(0))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let evict_file = (file_len > budget.limit_bytes()).then_some(&*file);
    let mut reader = BufReader::with_capacity(512 * 1024, &*file);
    let workers = budget.max_workers(worker_count().min(32));
    let mut node_builder = CompactNodeBuilder::for_file(file_len, budget);
    let xy_bloom = XyBloomFilter::new(file_len, budget);
    let cancelled = AtomicBool::new(false);

    type Pass1WorkerOut = (BoundedDictCounter, FxHashMap<u32, u64>, Vec<PbfBlockLoc>);
    let init_pass1 = || {
        (
            BoundedDictCounter::new(),
            FxHashMap::default(),
            Vec::<PbfBlockLoc>::new(),
        )
    };

    let (header, worker_results) = if workers <= 1 {
        let nb_cell = Mutex::new(node_builder);
        let (header, outs) = stream_pbf_blocks(
            &mut reader,
            StreamConfig {
                workers: 1,
                frame_batch: 4,
                evict_file,
                progress_label: Some("Stage 1"),
                seq_window: None,
            },
            &cancelled,
            init_pass1,
            |st: &mut Pass1WorkerOut, seq, off, len, data, scratch| {
                let (flags, sorted, nodes) =
                    scan_block_pass1(data, &mut st.0, &mut st.1, &xy_bloom, scratch)?;
                nb_cell
                    .lock()
                    .unwrap()
                    .push_seq(seq, sorted, nodes, budget)?;
                if flags != 0 {
                    st.2.push(PbfBlockLoc {
                        seq,
                        offset: off,
                        len,
                        flags,
                    });
                }
                Ok(true)
            },
            Ok,
        )?;
        node_builder = nb_cell.into_inner().unwrap();
        (header, outs)
    } else {
        let seq_window = SeqWindow::new(workers * 4);
        let (header, outs, built) = std::thread::scope(
            |scope| -> Result<(Header, Vec<Pass1WorkerOut>, CompactNodeBuilder)> {
                let (node_tx, node_rx) =
                    mpsc::sync_channel::<(usize, bool, Vec<RawNode>)>(workers * 4);
                let cancelled_w = &cancelled;
                let seq_win_ref = &seq_window;
                let writer_handle = scope.spawn(move || -> Result<CompactNodeBuilder> {
                    let mut guard = CancelOnDrop::new(cancelled_w, Some(seq_win_ref));
                    let mut nb = node_builder;
                    while let Ok((seq, sorted, nodes)) = node_rx.recv() {
                        if cancelled_w.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Err(err) = nb.push_seq(seq, sorted, nodes, budget) {
                            cancelled_w.store(true, Ordering::Relaxed);
                            seq_win_ref.wake_all();
                            drop(node_rx);
                            guard.disarm();
                            return Err(err);
                        }
                        seq_win_ref.advance(nb.next_seq());
                    }
                    drop(node_rx);
                    guard.disarm();
                    Ok(nb)
                });

                let stream_res = {
                    let node_tx = node_tx;
                    stream_pbf_blocks(
                        &mut reader,
                        StreamConfig {
                            workers,
                            frame_batch: 4,
                            evict_file,
                            progress_label: Some("Stage 1"),
                            seq_window: Some(&seq_window),
                        },
                        &cancelled,
                        init_pass1,
                        |st: &mut Pass1WorkerOut, seq, off, len, data, scratch| {
                            let (flags, sorted, nodes) =
                                scan_block_pass1(data, &mut st.0, &mut st.1, &xy_bloom, scratch)?;
                            if node_tx.send((seq, sorted, nodes)).is_err() {
                                return Ok(false);
                            }
                            if flags != 0 {
                                st.2.push(PbfBlockLoc {
                                    seq,
                                    offset: off,
                                    len,
                                    flags,
                                });
                            }
                            Ok(true)
                        },
                        Ok,
                    )
                };
                let writer_res = writer_handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("CompactNodeBuilder writer panicked"))?;
                let (header, outs) = stream_res?;
                let built = writer_res?;
                Ok((header, outs, built))
            },
        )?;
        node_builder = built;
        (header, outs)
    };

    let mut counters = Vec::with_capacity(worker_results.len());
    let mut merged_samples: FxHashMap<u32, u64> = FxHashMap::default();
    let mut block_locs = Vec::new();
    for (c, samples, mut locs) in worker_results {
        counters.push(c);
        for (k, v) in samples {
            *merged_samples.entry(k).or_insert(0) += v;
        }
        block_locs.append(&mut locs);
    }
    let merged_counter = BoundedDictCounter::merge_all(counters);
    if workers > 1 {
        block_locs.sort_unstable_by_key(|b| b.seq);
    }

    let dictionary = merged_counter.build_dictionary(options);
    let mut node_store = node_builder.finish(budget)?;
    node_store.merge_spatial_samples(merged_samples);
    Ok((
        header,
        dictionary,
        node_store,
        block_locs,
        xy_bloom.into_dup(),
    ))
}

/// Read and decompress a single indexed PBF block at `loc` via positioned `pread`.
pub(super) fn read_indexed_block<'a>(
    file: &File,
    loc: PbfBlockLoc,
    raw_buf: &mut Vec<u8>,
    decoder: &mut Decompress,
    out_buf: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    raw_buf.resize(loc.len as usize, 0);
    read_file_exact_at(file, loc.offset, raw_buf)?;
    decompress_blob_into(raw_buf, decoder, out_buf)
}

/// Pass 2 helper: decode ONLY relations from an indexed block with dictionary-coded inline tags.
pub(super) fn decode_relations_from_block(
    data: &[u8],
    dict: &Dictionary,
    scratch: &mut DecodeScratch,
    out: &mut ExtRelChunk,
) -> Result<()> {
    let blk = parse_primitive_block(data)?;
    scratch.tag_cache.reset(blk.raw_strings.len());
    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            if gfield != 4 || gwt != 2 {
                gw.skip(gwt)?;
                continue;
            }
            decode_ext_relation_into(gw.bytes()?, &blk.raw_strings, dict, scratch, out)?;
        }
    }
    Ok(())
}

/// Pass 2 helper: decode ONLY ways from an indexed block with dictionary-coded inline tags.
/// When `keep_tags` is `false` (Stage 4 Pass A / Phase 4.1), skips tag encoding completely
/// for open ways and avoids retaining any tag bytes for closed ways.
pub(super) fn decode_ways_from_block(
    data: &[u8],
    dict: &Dictionary,
    keep_tags: bool,
    scratch: &mut DecodeScratch,
    out_ways: &mut Vec<ExtRawWay>,
    out_refs: &mut Vec<i64>,
    out_tags: &mut Vec<u8>,
) -> Result<()> {
    let blk = parse_primitive_block(data)?;
    scratch.tag_cache.reset(blk.raw_strings.len());
    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            if gfield != 3 || gwt != 2 {
                gw.skip(gwt)?;
                continue;
            }
            let (id, ref_start, ref_len) =
                parse_way_fields(gw.bytes()?, &mut scratch.keys, &mut scratch.vals, out_refs)?;
            let tag_start = out_tags.len();
            let (tag_len, is_area_if_closed) = if keep_tags {
                for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
                    scratch
                        .tag_cache
                        .append_tag(out_tags, k, v, &blk.raw_strings, dict)?;
                }
                let tl = (out_tags.len() - tag_start) as u32;
                let area = tl > 0 && area_way_encoded(&out_tags[tag_start..], dict);
                (tl, area)
            } else {
                let area = eval_way_area_if_closed(
                    ref_len,
                    out_refs,
                    ref_start,
                    &blk.raw_strings,
                    dict,
                    scratch,
                    out_tags,
                )?;
                (0, area)
            };
            out_ways.push(ExtRawWay {
                id,
                tag_start,
                tag_len,
                ref_start,
                ref_len,
                is_area_if_closed,
            });
        }
    }
    Ok(())
}

/// Pass 2 helper: decode ONLY tagged nodes `(id, tag_start, tag_len)` + encoded tags
/// from an indexed block (skips coordinate decoding & projection completely!).
pub(super) fn decode_tagged_nodes_from_block(
    data: &[u8],
    dict: &Dictionary,
    scratch: &mut DecodeScratch,
    out_nodes: &mut Vec<(i64, usize, u32)>,
    out_tags: &mut Vec<u8>,
) -> Result<()> {
    let blk = parse_primitive_block(data)?;
    scratch.tag_cache.reset(blk.raw_strings.len());
    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            match (gfield, gwt) {
                (1, 2) => {
                    let (id, _, _) = parse_simple_node_fields(
                        gw.bytes()?,
                        &mut scratch.keys,
                        &mut scratch.vals,
                        false,
                    )?;
                    if !scratch.keys.is_empty() {
                        let tag_start = out_tags.len();
                        for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
                            scratch
                                .tag_cache
                                .append_tag(out_tags, k, v, &blk.raw_strings, dict)?;
                        }
                        let tag_len = (out_tags.len() - tag_start) as u32;
                        out_nodes.push((id, tag_start, tag_len));
                    }
                }
                (2, 2) => {
                    let dense_data =
                        parse_dense_nodes(gw.bytes()?, &mut scratch.dense, true, false)?;
                    let raw_strings = &blk.raw_strings;
                    let tag_cache = &mut scratch.tag_cache;
                    for_each_dense_node_tags(dense_data, &scratch.dense, |raw_id, tags| {
                        let tag_start = out_tags.len();
                        tags.for_each(|k, v| {
                            tag_cache.append_tag(out_tags, k, v, raw_strings, dict)
                        })?;
                        let tag_len = (out_tags.len() - tag_start) as u32;
                        if tag_len > 0 {
                            out_nodes.push((raw_id, tag_start, tag_len));
                        }
                        Ok(())
                    })?;
                }
                _ => gw.skip(gwt)?,
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Parallel Upfront Dictionary Sampling & Fused Single-Pass PBF Scanner
// ---------------------------------------------------------------------------

/// Lightweight string/tag frequency counter over a single decompressed `PrimitiveBlock`.
/// Skips coordinate projection and geometry allocation completely; used by `sample_dictionary`.
fn count_block_strings_only(
    data: &[u8],
    counter: &mut BoundedDictCounter,
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let blk = parse_primitive_block(data)?;
    scratch.block_key_counts.clear();
    scratch.block_key_counts.resize(blk.raw_strings.len(), 0);
    scratch.block_val_counts.clear();
    scratch.block_val_counts.resize(blk.raw_strings.len(), 0);

    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            match (gfield, gwt) {
                (1, 2) | (3, 2) => {
                    count_entity_tags(
                        gw.bytes()?,
                        &mut scratch.block_key_counts,
                        &mut scratch.block_val_counts,
                        None,
                        false,
                    )?;
                }
                (2, 2) => {
                    let dense_data =
                        parse_dense_nodes(gw.bytes()?, &mut scratch.dense, false, false)?;
                    let key_counts = &mut scratch.block_key_counts;
                    let val_counts = &mut scratch.block_val_counts;
                    for_each_dense_tag_pair(dense_data, &scratch.dense, |k, v| {
                        *key_counts
                            .get_mut(k as usize)
                            .context("undefined PBF string index")? += 1;
                        *val_counts
                            .get_mut(v as usize)
                            .context("undefined PBF string index")? += 1;
                        Ok(())
                    })?;
                }
                (4, 2) => {
                    count_entity_tags(
                        gw.bytes()?,
                        &mut scratch.block_key_counts,
                        &mut scratch.block_val_counts,
                        None,
                        true,
                    )?;
                }
                _ => gw.skip(gwt)?,
            }
        }
    }

    flush_block_string_counts(
        &blk.raw_strings,
        &scratch.block_key_counts,
        &scratch.block_val_counts,
        counter,
    )
}

/// Find the next occurrence of `needle` inside `haystack` starting at byte index `from`.
#[inline]
fn find_marker(haystack: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from + needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut i = from;
    let end = haystack.len() - needle.len();
    while i <= end {
        if let Some(rel) = haystack[i..=end].iter().position(|&b| b == first) {
            let pos = i + rel;
            if &haystack[pos..pos + needle.len()] == needle {
                return Some(pos);
            }
            i = pos + 1;
        } else {
            return None;
        }
    }
    None
}

/// Parallel upfront dictionary sampler (~0.2-1.0s on 90 GiB Planet):
/// Probes `256..=1024` evenly spaced offsets across the seekable `.osm.pbf` file in
/// parallel, locates `OSMData` BlobHeaders via the protobuf tag `b"\x0a\x07OSMData"`,
/// validates + decompresses each sampled block, and builds the 32K GOL `Dictionary`
/// BEFORE Stage 1 begins — enabling fused single-pass encoding of node tags, relations,
/// and Phase 4.1 way-vertex requests!
///
/// Returns `Ok(None)` if the file layout does not yield enough valid sampled blocks
/// (triggering a clean fallback to the exact two-pass `pass1_scan_and_nodes`).
pub(super) fn sample_dictionary(
    file: &File,
    file_len: u64,
    options: BuildOptions,
    workers: usize,
    min_valid_blocks: usize,
) -> Result<Option<Dictionary>> {
    if file_len < 16 {
        return Ok(None);
    }
    // Validate `OSMHeader` at offset 0.
    let mut len_bytes = [0u8; 4];
    read_file_exact_at(file, 0, &mut len_bytes)?;
    let hlen0 = u32::from_be_bytes(len_bytes) as usize;
    if !(1..64 * 1024).contains(&hlen0) || 4 + hlen0 as u64 > file_len {
        return Ok(None);
    }
    let mut hdr0 = vec![0u8; hlen0];
    read_file_exact_at(file, 4, &mut hdr0)?;
    let Ok((kind0, size0)) = decode_blob_header(&hdr0) else {
        return Ok(None);
    };
    if kind0 != "OSMHeader" || !(1..=(MAX_BLOB as i32)).contains(&size0) {
        return Ok(None);
    }
    let hdr_blob_off = 4 + hlen0 as u64;
    if hdr_blob_off + size0 as u64 > file_len {
        return Ok(None);
    }
    let mut hdr_blob = vec![0u8; size0 as usize];
    read_file_exact_at(file, hdr_blob_off, &mut hdr_blob)?;
    let _header = parse_header(&hdr_blob)?;

    const OSMDATA_MARKER: &[u8] = b"\x0a\x07OSMData";
    let small_file = file_len <= 4 * 1024 * 1024;
    let num_probes: usize = if file_len >= 8 * 1024 * 1024 * 1024 {
        1024
    } else if file_len >= 64 * 1024 * 1024 {
        256
    } else if small_file {
        1
    } else {
        (file_len / (1024 * 1024)).clamp(4, 64) as usize
    };
    let window_len = (4 * 1024 * 1024).min(file_len as usize);
    let step = file_len / (num_probes as u64).max(1);
    let next_probe = AtomicUsize::new(0);

    let sample_worker = || -> (BoundedDictCounter, usize) {
        let mut counter = BoundedDictCounter::new();
        let mut valid = 0usize;
        let mut win_buf = vec![0u8; window_len];
        let mut extra_blob = Vec::new();
        let mut raw_buf = Vec::new();
        let mut dec = Decompress::new(true);
        let mut scratch = DecodeScratch::new();
        loop {
            let p = next_probe.fetch_add(1, Ordering::Relaxed);
            if p >= num_probes {
                break;
            }
            let off = if small_file {
                0
            } else {
                (p as u64).saturating_mul(step)
            };
            let to_read = (file_len - off).min(window_len as u64) as usize;
            if to_read < 16 {
                continue;
            }
            if read_file_exact_at(file, off, &mut win_buf[..to_read]).is_err() {
                continue;
            }
            let mut scan = 4usize;
            while let Some(pos) = find_marker(&win_buf[..to_read], scan, OSMDATA_MARKER) {
                scan = pos + 1;
                let hlen = u32::from_be_bytes(win_buf[pos - 4..pos].try_into().unwrap()) as usize;
                if !(9..=128).contains(&hlen) || pos + hlen > to_read {
                    continue;
                }
                let Ok((kind, size)) = decode_blob_header(&win_buf[pos..pos + hlen]) else {
                    continue;
                };
                if kind != "OSMData" || !(1..=(MAX_BLOB as i32)).contains(&size) {
                    continue;
                }
                let blob_len = size as usize;
                let blob_off = off + (pos + hlen) as u64;
                if blob_off + blob_len as u64 > file_len {
                    continue;
                }
                let blob_slice: &[u8] = if pos + hlen + blob_len <= to_read {
                    &win_buf[pos + hlen..pos + hlen + blob_len]
                } else {
                    extra_blob.resize(blob_len, 0);
                    if read_file_exact_at(file, blob_off, &mut extra_blob).is_err() {
                        continue;
                    }
                    extra_blob.as_slice()
                };
                let Ok(data) = decompress_blob_into(blob_slice, &mut dec, &mut raw_buf) else {
                    continue;
                };
                if count_block_strings_only(data, &mut counter, &mut scratch).is_ok() {
                    valid += 1;
                    if small_file {
                        scan = pos + hlen + blob_len;
                    } else {
                        break;
                    }
                }
            }
        }
        (counter, valid)
    };

    let results: Vec<(BoundedDictCounter, usize)> = if workers <= 1 || num_probes <= 1 {
        vec![sample_worker()]
    } else {
        let nthreads = workers.min(num_probes);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nthreads);
            for _ in 0..nthreads {
                handles.push(scope.spawn(sample_worker));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut total_valid = 0usize;
    let mut counters = Vec::with_capacity(results.len());
    for (c, v) in results {
        total_valid += v;
        counters.push(c);
    }
    if total_valid < min_valid_blocks {
        return Ok(None);
    }
    let merged = BoundedDictCounter::merge_all(counters);
    let dict = merged.build_dictionary(options);
    Ok(Some(dict))
}

/// Output of decoding a single `OSMData` block in the fused single-pass Stage 1 pipeline
/// (using an upfront sampled `Dictionary`).
pub(super) struct FusedBlockOut {
    pub seq: usize,
    pub loc: PbfBlockLoc,
    pub nodes_sorted: bool,
    pub nodes: Vec<RawNode>,
    /// `(local_node_idx_in_block, tag_start, tag_len)` into `node_tag_bytes`.
    pub tagged_nodes: Vec<(u32, usize, u32)>,
    pub node_tag_bytes: Vec<u8>,
    pub ways: Vec<ExtRawWay>,
    pub way_refs: Vec<i64>,
    pub rels: ExtRelChunk,
}

#[allow(clippy::too_many_arguments)]
fn decode_block_fused(
    data: &[u8],
    seq: usize,
    offset: u64,
    len: u32,
    dict: &Dictionary,
    decode_ways: bool,
    spatial_samples: &mut FxHashMap<u32, u64>,
    xy_bloom: &XyBloomFilter,
    scratch: &mut DecodeScratch,
) -> Result<FusedBlockOut> {
    let blk = parse_primitive_block(data)?;
    scratch.block_nodes.clear();
    scratch.tag_cache.reset(blk.raw_strings.len());
    let mut prev_node_id = i64::MIN;
    let mut nodes_sorted = true;
    let mut block_flags = 0u8;
    let mtable = stage::merc_table();

    let mut tagged_nodes: Vec<(u32, usize, u32)> = Vec::new();
    let mut node_tag_bytes: Vec<u8> = Vec::new();
    let mut ways: Vec<ExtRawWay> = Vec::new();
    let mut way_refs: Vec<i64> = Vec::new();
    let mut tmp_way_tags: Vec<u8> = Vec::new();
    let mut rels = ExtRelChunk::new();

    for &group_bytes in &blk.groups {
        let mut gw = Wire::new(group_bytes);
        while let Some((gfield, gwt)) = gw.next_tag()? {
            match (gfield, gwt) {
                (1, 2) => {
                    let (id, lon, lat) = parse_simple_node_fields(
                        gw.bytes()?,
                        &mut scratch.keys,
                        &mut scratch.vals,
                        true,
                    )?;
                    let (x, y) = blk.project_raw(
                        id,
                        lon.context("missing longitude")?,
                        lat.context("missing latitude")?,
                        mtable,
                    )?;
                    object_id(0, id)?;
                    let local_idx = push_block_node(
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        id,
                        x,
                        y,
                    );
                    if !scratch.keys.is_empty() {
                        block_flags |= BLOCK_HAS_TAGGED_NODES;
                        let tag_start = node_tag_bytes.len();
                        for (&k, &v) in scratch.keys.iter().zip(&scratch.vals) {
                            scratch.tag_cache.append_tag(
                                &mut node_tag_bytes,
                                k,
                                v,
                                &blk.raw_strings,
                                dict,
                            )?;
                        }
                        let tag_len = (node_tag_bytes.len() - tag_start) as u32;
                        tagged_nodes.push((local_idx, tag_start, tag_len));
                    }
                }
                (2, 2) => {
                    let dense_data =
                        parse_dense_nodes(gw.bytes()?, &mut scratch.dense, true, true)?;
                    let raw_strings = &blk.raw_strings;
                    let tag_cache = &mut scratch.tag_cache;
                    for_each_dense_node(
                        dense_data,
                        &scratch.dense,
                        &blk,
                        mtable,
                        &mut scratch.block_nodes,
                        &mut prev_node_id,
                        &mut nodes_sorted,
                        |_, local_idx, tags| {
                            let tag_start = node_tag_bytes.len();
                            tags.for_each(|k, v| {
                                tag_cache.append_tag(&mut node_tag_bytes, k, v, raw_strings, dict)
                            })?;
                            let tag_len = (node_tag_bytes.len() - tag_start) as u32;
                            if tag_len > 0 {
                                block_flags |= BLOCK_HAS_TAGGED_NODES;
                                tagged_nodes.push((local_idx, tag_start, tag_len));
                            }
                            Ok(())
                        },
                    )?;
                }
                (3, 2) => {
                    block_flags |= BLOCK_HAS_WAYS;
                    let way_bytes = gw.bytes()?;
                    if !decode_ways {
                        let mut ww = Wire::new(way_bytes);
                        let mut id = 0i64;
                        while let Some((wf, wwt)) = ww.next_tag()? {
                            if wf == 1 && wwt == 0 {
                                id = ww.varint()? as i64;
                            } else {
                                ww.skip(wwt)?;
                            }
                        }
                        object_id(1, id)?;
                    } else {
                        let (id, ref_start, ref_len) = parse_way_fields(
                            way_bytes,
                            &mut scratch.keys,
                            &mut scratch.vals,
                            &mut way_refs,
                        )?;
                        let is_area_if_closed = eval_way_area_if_closed(
                            ref_len,
                            &way_refs,
                            ref_start,
                            &blk.raw_strings,
                            dict,
                            scratch,
                            &mut tmp_way_tags,
                        )?;
                        ways.push(ExtRawWay {
                            id,
                            tag_start: 0,
                            tag_len: 0,
                            ref_start,
                            ref_len,
                            is_area_if_closed,
                        });
                    }
                }
                (4, 2) => {
                    block_flags |= BLOCK_HAS_RELATIONS;
                    decode_ext_relation_into(
                        gw.bytes()?,
                        &blk.raw_strings,
                        dict,
                        scratch,
                        &mut rels,
                    )?;
                }
                _ => gw.skip(gwt)?,
            }
        }
    }

    let nodes = std::mem::take(&mut scratch.block_nodes);
    observe_block_nodes(&nodes, xy_bloom, spatial_samples);
    Ok(FusedBlockOut {
        seq,
        loc: PbfBlockLoc {
            seq,
            offset,
            len,
            flags: block_flags,
        },
        nodes_sorted,
        nodes,
        tagged_nodes,
        node_tag_bytes,
        ways,
        way_refs,
        rels,
    })
}

/// Stream the entire `.osm.pbf` once in parallel using an upfront sampled `Dictionary`,
/// delivering decoded `FusedBlockOut`s to `on_block` in strict `seq` order (`0, 1, 2, ...`).
///
/// If `on_block` returns `Ok(false)` (e.g. non-standard interleaved node/way blocks),
/// streaming cancels cleanly and returns `(header, samples, false)` so the caller can
/// fall back to the exact two-pass `pass1_scan_and_nodes`.
pub(super) fn stream_pbf_fused(
    file: &mut File,
    dict: &Dictionary,
    budget: &MemoryBudget,
    decode_ways: &AtomicBool,
    xy_bloom: &XyBloomFilter,
    mut on_block: impl FnMut(FusedBlockOut) -> Result<bool> + Send,
) -> Result<(Header, FxHashMap<u32, u64>, bool)> {
    file.seek(SeekFrom::Start(0))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let evict_file = (file_len > budget.limit_bytes()).then_some(&*file);
    let mut reader = BufReader::with_capacity(512 * 1024, &*file);
    let workers = budget.max_workers(worker_count().min(32));
    let cancelled = AtomicBool::new(false);
    let mut merged_samples: FxHashMap<u32, u64> = FxHashMap::default();

    let (header, worker_samples, completed) = if workers <= 1 {
        let on_block_cell = Mutex::new(on_block);
        let ok_flag = AtomicBool::new(true);
        let (header, outs) = stream_pbf_blocks(
            &mut reader,
            StreamConfig {
                workers: 1,
                frame_batch: 4,
                evict_file,
                progress_label: Some("Stage 1 (fused)"),
                seq_window: None,
            },
            &cancelled,
            FxHashMap::default,
            |samples: &mut FxHashMap<u32, u64>, seq, off, len, data, scratch| {
                let blk = decode_block_fused(
                    data,
                    seq,
                    off,
                    len,
                    dict,
                    decode_ways.load(Ordering::Relaxed),
                    samples,
                    xy_bloom,
                    scratch,
                )?;
                if !on_block_cell.lock().unwrap()(blk)? {
                    ok_flag.store(false, Ordering::Relaxed);
                    return Ok(false);
                }
                Ok(true)
            },
            Ok,
        )?;
        (header, outs, ok_flag.load(Ordering::Relaxed))
    } else {
        type FusedStreamOut = (Header, Vec<FxHashMap<u32, u64>>, bool);
        let seq_window = SeqWindow::new(workers * 4);
        std::thread::scope(|scope| -> Result<FusedStreamOut> {
            let (out_tx, out_rx) = mpsc::sync_channel::<FusedBlockOut>(workers * 2);
            let cancelled_c = &cancelled;
            let seq_win_ref = &seq_window;
            let consumer_handle = scope.spawn(move || -> Result<bool> {
                let mut guard = CancelOnDrop::new(cancelled_c, Some(seq_win_ref));
                let mut next_seq = 0usize;
                let mut pending: BTreeMap<usize, FusedBlockOut> = BTreeMap::new();
                let mut ok_complete = true;
                while let Ok(blk) = out_rx.recv() {
                    if cancelled_c.load(Ordering::Relaxed) {
                        ok_complete = false;
                        break;
                    }
                    pending.insert(blk.seq, blk);
                    while let Some(ready) = pending.remove(&next_seq) {
                        next_seq += 1;
                        match on_block(ready) {
                            Ok(true) => {}
                            Ok(false) => {
                                cancelled_c.store(true, Ordering::Relaxed);
                                seq_win_ref.wake_all();
                                ok_complete = false;
                                break;
                            }
                            Err(err) => {
                                cancelled_c.store(true, Ordering::Relaxed);
                                seq_win_ref.wake_all();
                                drop(out_rx);
                                guard.disarm();
                                return Err(err);
                            }
                        }
                    }
                    seq_win_ref.advance(next_seq);
                    if !ok_complete {
                        break;
                    }
                }
                // Drop `out_rx` immediately so any worker blocked on `out_tx.send` wakes!
                drop(out_rx);
                guard.disarm();
                Ok(ok_complete)
            });

            let stream_res = {
                let out_tx = out_tx;
                stream_pbf_blocks(
                    &mut reader,
                    StreamConfig {
                        workers,
                        frame_batch: 4,
                        evict_file,
                        progress_label: Some("Stage 1 (fused)"),
                        seq_window: Some(&seq_window),
                    },
                    &cancelled,
                    FxHashMap::default,
                    |samples: &mut FxHashMap<u32, u64>, seq, off, len, data, scratch| {
                        let blk = decode_block_fused(
                            data,
                            seq,
                            off,
                            len,
                            dict,
                            decode_ways.load(Ordering::Relaxed),
                            samples,
                            xy_bloom,
                            scratch,
                        )?;
                        Ok(out_tx.send(blk).is_ok())
                    },
                    Ok,
                )
            };
            let consumer_res = consumer_handle
                .join()
                .map_err(|_| anyhow::anyhow!("PBF fused pass1 consumer panicked"))?;
            let (header, outs) = stream_res?;
            let consumer_ok = consumer_res?;
            Ok((header, outs, consumer_ok))
        })?
    };

    for s in worker_samples {
        for (k, v) in s {
            *merged_samples.entry(k).or_insert(0) += v;
        }
    }
    Ok((header, merged_samples, completed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeatureType, Library, build::build_pbf};
    use prost::Message;
    use std::fs;

    #[derive(Message, Clone)]
    struct TestBlobHeader {
        #[prost(string, tag = "1")]
        kind: String,
        #[prost(int32, tag = "3")]
        size: i32,
    }
    #[derive(Message, Clone)]
    struct TestBlob {
        #[prost(bytes, optional, tag = "1")]
        raw: Option<Vec<u8>>,
        #[prost(int32, optional, tag = "2")]
        raw_size: Option<i32>,
        #[prost(bytes, optional, tag = "3")]
        zlib: Option<Vec<u8>>,
    }
    #[derive(Message, Clone)]
    struct TestHeader {
        #[prost(string, repeated, tag = "4")]
        required: Vec<String>,
        #[prost(uint64, optional, tag = "32")]
        timestamp: Option<u64>,
        #[prost(uint64, tag = "33")]
        sequence: u64,
    }
    #[derive(Message, Clone)]
    struct TestBlock {
        #[prost(message, optional, tag = "1")]
        table: Option<TestStringTable>,
        #[prost(message, repeated, tag = "2")]
        groups: Vec<TestGroup>,
        #[prost(int32, optional, tag = "17", default = "100")]
        granularity: Option<i32>,
        #[prost(int64, tag = "19")]
        lat_offset: i64,
        #[prost(int64, tag = "20")]
        lon_offset: i64,
    }
    #[derive(Message, Clone)]
    struct TestStringTable {
        #[prost(bytes, repeated, tag = "1")]
        strings: Vec<Vec<u8>>,
    }
    #[derive(Message, Clone)]
    struct TestGroup {
        #[prost(message, repeated, tag = "1")]
        nodes: Vec<TestNode>,
        #[prost(message, repeated, tag = "3")]
        ways: Vec<TestWay>,
        #[prost(message, repeated, tag = "4")]
        relations: Vec<TestRelation>,
    }
    #[derive(Message, Clone)]
    struct TestNode {
        #[prost(sint64, tag = "1")]
        id: i64,
        #[prost(uint32, repeated, tag = "2")]
        keys: Vec<u32>,
        #[prost(uint32, repeated, tag = "3")]
        vals: Vec<u32>,
        #[prost(sint64, optional, tag = "8")]
        lat: Option<i64>,
        #[prost(sint64, optional, tag = "9")]
        lon: Option<i64>,
    }
    #[derive(Message, Clone)]
    struct TestWay {
        #[prost(int64, tag = "1")]
        id: i64,
        #[prost(uint32, repeated, tag = "2")]
        keys: Vec<u32>,
        #[prost(uint32, repeated, tag = "3")]
        vals: Vec<u32>,
        #[prost(sint64, repeated, tag = "8")]
        refs: Vec<i64>,
    }
    #[derive(Message, Clone)]
    struct TestRelation {
        #[prost(int64, tag = "1")]
        id: i64,
        #[prost(uint32, repeated, tag = "2")]
        keys: Vec<u32>,
        #[prost(uint32, repeated, tag = "3")]
        vals: Vec<u32>,
        #[prost(int32, repeated, tag = "8")]
        roles: Vec<i32>,
        #[prost(sint64, repeated, tag = "9")]
        refs: Vec<i64>,
        #[prost(int32, repeated, tag = "10")]
        types: Vec<i32>,
    }

    fn frame(kind: &str, data: Vec<u8>) -> Vec<u8> {
        let blob = TestBlob {
            raw: Some(data),
            ..Default::default()
        }
        .encode_to_vec();
        let head = TestBlobHeader {
            kind: kind.into(),
            size: blob.len() as i32,
        }
        .encode_to_vec();
        let mut bytes = (head.len() as u32).to_be_bytes().to_vec();
        bytes.extend(head);
        bytes.extend(blob);
        bytes
    }

    #[test]
    fn raw_unordered_subset_with_simple_nodes_and_missing_references() -> Result<()> {
        let mut input = frame(
            "OSMHeader",
            TestHeader {
                required: vec!["OsmSchema-V0.6".into()],
                timestamp: Some(1_500_000_000),
                sequence: 42,
            }
            .encode_to_vec(),
        );
        let id = 9_123_456_789;
        let groups = vec![
            TestGroup {
                relations: vec![TestRelation {
                    id: 2,
                    roles: vec![0, 1, 1],
                    types: vec![1, 0, 1],
                    refs: vec![4, id - 4, 5 - id],
                    ..Default::default()
                }],
                ..Default::default()
            },
            TestGroup {
                ways: vec![
                    TestWay {
                        id: 4,
                        refs: vec![id, 1],
                        ..Default::default()
                    },
                    TestWay {
                        id: 5,
                        refs: vec![id, 9],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            TestGroup {
                nodes: vec![
                    TestNode {
                        id,
                        lon: Some(0),
                        lat: Some(0),
                        ..Default::default()
                    },
                    TestNode {
                        id: id + 1,
                        lon: Some(100),
                        lat: Some(-100),
                        ..Default::default()
                    },
                    TestNode {
                        id: id + 2,
                        lon: Some(200),
                        lat: Some(100),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ];
        let block = TestBlock {
            table: Some(TestStringTable {
                strings: vec![vec![], b"stop".to_vec()],
            }),
            granularity: Some(1000),
            lat_offset: -1_000_000_000,
            lon_offset: 2_000_000_000,
            groups,
        };
        input.extend(frame("OSMData", block.encode_to_vec()));
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("raw.pbf");
        let dest = dir.path().join("raw.gol");
        fs::write(&src, &input)?;
        let report = build_pbf(&src, &dest)?;
        assert_eq!(
            (report.features, report.omitted_ways, report.omitted_members),
            (4, 1, 1)
        );
        let bytes = fs::read(&dest)?;
        assert_eq!(u64::from_le_bytes(bytes[128..136].try_into()?), 42);
        assert_eq!(
            u64::from_le_bytes(bytes[136..144].try_into()?),
            1_500_000_000_000
        );
        let lib = Library::open(&dest)?;
        for feature in lib.features() {
            let f = feature?;
            if f.kind() == FeatureType::Node && f.id().id == id as u64 {
                use crate::units::angle::degree;
                let position = f.point()?.unwrap().lon_lat();
                let x = position.longitude.get::<degree>();
                let y = position.latitude.get::<degree>();
                assert!((x - 2.0).abs() < 1e-7 && (y + 1.0).abs() < 1e-7);
            }
            if f.kind() == FeatureType::Relation {
                let ids = f
                    .members()?
                    .map(|m| m.map(|m| m.feature.id().id))
                    .collect::<crate::Result<Vec<_>>>()?;
                assert_eq!(ids, [4, id as u64]);
            }
        }
        Ok(())
    }

    #[test]
    fn history_and_invalid_required_features_are_rejected() -> Result<()> {
        for feature in ["HistoricalInformation", "Unknown"] {
            let bytes = frame(
                "OSMHeader",
                TestHeader {
                    required: vec!["OsmSchema-V0.6".into(), feature.into()],
                    ..Default::default()
                }
                .encode_to_vec(),
            );
            assert!(
                read(&*bytes, &MemoryBudget::unlimited())
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(feature)
            );
        }
        Ok(())
    }
}
