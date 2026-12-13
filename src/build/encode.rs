// Write the spatial leaves and their tag tables first. Once every feature has
// a local anchor, bodies, backlinks and exports can refer to one another.
use super::{
    dictionary::Dictionary,
    directory::Placement,
    stage::BuiltDataset,
    strings::{FxHashMap, StrMeta},
    tags::{
        DecodedKey, DecodedVal, EncodedTagIter, encoded_tag_categories, encoded_tag_value_order,
    },
    varint,
};
use anyhow::{Result, ensure};
use std::cmp::Reverse;

pub(super) const MAX_KEY_INDEXES: u8 = 20;
// Narrower branch arrays prune smaller windows while keeping feature leaves
// large enough for sequential scans.
pub(super) const RTREE_BRANCH_FANOUT: usize = 8;
pub(super) const RTREE_LEAF_SIZE: usize = 32;

pub(super) fn put(bytes: &mut [u8], offset: usize, word: u32) {
    bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
}
pub(super) fn string(bytes: &mut Vec<u8>, s: &str) {
    varint(bytes, s.len() as u64);
    bytes.extend(s.as_bytes());
}
#[inline]
fn delta(from: usize, to: usize) -> i32 {
    // GOL tile length (and hence any intra-tile distance) is below 1 GiB.
    to as i32 - from as i32
}
#[inline]
fn pointer(bytes: &mut [u8], from: usize, to: usize, flags: u32) {
    put(bytes, from, delta(from, to) as u32 | flags);
}
#[inline]
fn align(bytes: &mut Vec<u8>) {
    bytes.resize(bytes.len().next_multiple_of(4), 0);
}
#[inline]
fn word(bytes: &mut Vec<u8>, w: u32) {
    bytes.extend(w.to_le_bytes());
}

const MAX_TILE_BYTES: usize = (1 << 30) - 4;

struct TagSet<T> {
    tags: T,
    categories: u32,
    value_order: u32,
}

struct Record {
    id: i64,
    spatial_order: u64,
    bounds: [i32; 4],
    entry_idx: u32,
    feat_idx: u32,
    tex: u32, // `u32::MAX` if not exported
    tags: u32,
    categories: u32,
    anchor: u32, // byte offset of feature anchor inside tile buffer
    flags: u16,
}
impl Record {
    #[inline]
    fn index(&self) -> usize {
        if self.flags & 2 != 0 {
            2
        } else {
            match self.id % 4 {
                0 => 0,
                1 => 1,
                _ => 3,
            }
        }
    }
}

// Compile-time 4-bit-per-axis Hilbert state-transition table (4 states x 256 byte
// combinations = 2 KiB, fits in L1 cache). Each entry packs `(next_state << 8) | hilbert_byte`.
const HILBERT_LUT: [u16; 1024] = {
    let mut lut = [0u16; 1024];
    let mut state = 0usize;
    while state < 4 {
        let mut xy = 0usize;
        while xy < 256 {
            let mut x = (xy >> 4) & 0xf;
            let mut y = xy & 0xf;
            let mut s = state;
            let mut out = 0u16;
            let mut bit = 4usize;
            while bit > 0 {
                bit -= 1;
                let rx = (x >> bit) & 1;
                let ry = (y >> bit) & 1;
                let (east, north) = match s {
                    0 => (rx, ry),
                    1 => (ry, rx),
                    2 => (rx ^ 1, ry ^ 1),
                    _ => (ry ^ 1, rx ^ 1),
                };
                out = (out << 2) | (((3 * east) ^ north) as u16);
                if north == 0 {
                    // Composing swap (and optional invert) on the remaining bits in the Klein-4 group.
                    if east != 0 {
                        s ^= 3;
                    } else {
                        s ^= 1;
                    }
                }
            }
            let _ = (&mut x, &mut y);
            lut[(state << 8) | xy] = ((s as u16) << 8) | out;
            xy += 1;
        }
        state += 1;
    }
    lut
};

// Hilbert order of feature centers keeps spatial neighbors together.
#[inline]
fn spatial_order(bounds: [i32; 4]) -> u64 {
    let center = |min, max| (((i64::from(min) + i64::from(max)) >> 1) - i64::from(i32::MIN)) as u32;
    let x = center(bounds[0], bounds[2]);
    let y = center(bounds[1], bounds[3]);
    let mut state = 0usize;
    let mut index = 0u64;
    let mut shift = 28i32;
    while shift >= 0 {
        let nibble_x = ((x >> shift) & 0xf) as usize;
        let nibble_y = ((y >> shift) & 0xf) as usize;
        let entry = HILBERT_LUT[(state << 8) | (nibble_x << 4) | nibble_y];
        index = (index << 8) | u64::from(entry & 0xff);
        state = (entry >> 8) as usize;
        shift -= 4;
    }
    index
}

#[inline]
fn tag_categories(tags: &[(u32, u32)], meta: &[StrMeta]) -> u32 {
    tags.iter()
        .fold(0u32, |mask, &(k, _)| mask | meta[k as usize].category_bit)
}

// Group values of the leading indexed key within a small spatial run.
// A feature's name is usually unique and provides no useful clustering.
#[inline]
fn tag_value_order(tags: &[(u32, u32)], meta: &[StrMeta], name_str_id: Option<u32>) -> u32 {
    tags.iter()
        .filter(|&&(k, _)| Some(k) != name_str_id)
        .filter_map(|&(k, v)| {
            let bit = meta[k as usize].category_bit;
            if bit == 0 {
                return None;
            }
            Some((bit.trailing_zeros() << 16) | u32::from(meta[v as usize].dict_code))
        })
        .min()
        .unwrap_or(u32::MAX)
}

trait TileSource<'a> {
    type StrKey: Copy + Eq + std::hash::Hash;
    type Tags: Copy;

    fn write_local_strings(
        &self,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<Self::StrKey, usize>,
        tag_sets: &[TagSet<Self::Tags>],
    );

    fn collect_tags(
        &self,
        tags: Self::Tags,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<Self::StrKey, usize>,
        local: &mut Vec<(&'a str, usize, Value)>,
        common: &mut Vec<(u16, Value)>,
    );

    fn foreign_target(&self, feat_idx: u32) -> Result<(u32, u32)>;
    fn parent_links(&self, r: &Record) -> &[u32];
    fn way_fnodes(&self, r: &Record) -> &[u32];
    fn append_way_coords(&self, r: &Record, dst: &mut Vec<u8>);

    fn push_rel_members(
        &self,
        r: &Record,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<Self::StrKey, usize>,
        anchors: &FxHashMap<u32, usize>,
        out: &mut Vec<(Target, Role)>,
    ) -> Result<()>;
}

struct TileEncoder<'a, S: TileSource<'a>> {
    bytes: Vec<u8>,
    strings: FxHashMap<S::StrKey, usize>,
    anchors: FxHashMap<u32, usize>,
    source: S,
    tag_sets: &'a [TagSet<S::Tags>],
    tables: Vec<Option<(usize, bool)>>,
    local_scratch: Vec<(&'a str, usize, Value)>,
    common_scratch: Vec<(u16, Value)>,
    tip: u32,
    branch_fanout: usize,
    leaf_size: usize,
}

#[inline]
fn intern_aligned<K: Copy + Eq + std::hash::Hash>(
    bytes: &mut Vec<u8>,
    strings: &mut FxHashMap<K, usize>,
    key: K,
    text: &str,
) -> usize {
    if let Some(&offset) = strings.get(&key) {
        return offset;
    }
    align(bytes); // also usable as a local tag key
    let offset = bytes.len();
    string(bytes, text);
    strings.insert(key, offset);
    offset
}

#[inline]
fn resolve_target<'a, S: TileSource<'a>>(
    anchors: &FxHashMap<u32, usize>,
    source: &S,
    feat_idx: u32,
) -> Result<Target> {
    if let Some(&p) = anchors.get(&feat_idx) {
        return Ok(Target::Local(p));
    }
    let (tip, tex) = source.foreign_target(feat_idx)?;
    Ok(Target::Foreign {
        tip: tip as i32,
        tex: tex as i32,
    })
}

type EncodedTileOut = (
    Vec<u8>,
    FxHashMap<u32, usize>,
    Vec<Option<(usize, bool)>>,
    Vec<(u16, Value)>,
);

#[allow(clippy::too_many_arguments)]
fn encode_tile_buckets<'a, S: TileSource<'a>>(
    tip: u32,
    entry_count: usize,
    export_count: usize,
    source: S,
    tag_sets: &'a [TagSet<S::Tags>],
    buckets: &mut [Vec<Record>; 4],
    branch_fanout: usize,
    leaf_size: usize,
    mut reuse_buf: Vec<u8>,
    mut anchors: FxHashMap<u32, usize>,
    mut tables: Vec<Option<(usize, bool)>>,
    mut common_scratch: Vec<(u16, Value)>,
) -> Result<EncodedTileOut> {
    reuse_buf.clear();
    let needed = 28 + entry_count * 64;
    if reuse_buf.capacity() < needed {
        reuse_buf.reserve(needed - reuse_buf.capacity());
    }
    anchors.clear();
    let want_anchors = entry_count / 2;
    if anchors.capacity() < want_anchors {
        anchors.reserve(want_anchors - anchors.capacity());
    }
    tables.clear();
    tables.resize(tag_sets.len(), None);
    common_scratch.clear();

    let mut tile = TileEncoder {
        bytes: reuse_buf,
        strings: FxHashMap::default(),
        anchors,
        source,
        tag_sets,
        tables,
        local_scratch: Vec::new(),
        common_scratch,
        tip,
        branch_fanout,
        leaf_size,
    };
    tile.bytes.resize(28, 0);
    tile.source
        .write_local_strings(&mut tile.bytes, &mut tile.strings, tile.tag_sets);
    tile.check_limit()?;

    for group in buckets.iter_mut() {
        if group.is_empty() {
            continue;
        }
        group.sort_unstable_by_key(|r| (r.categories, r.spatial_order, r.id));
        tile.index(group)?;
    }

    if export_count != 0 {
        word(&mut tile.bytes, export_count as u32);
        let exports = tile.bytes.len();
        pointer(&mut tile.bytes, 24, exports, 0);
        tile.bytes.resize(exports + 4 * export_count, 0);
        tile.check_limit()?;
        for group in buckets.iter() {
            for r in group {
                if r.tex != u32::MAX {
                    pointer(
                        &mut tile.bytes,
                        exports + 4 * (r.tex as usize),
                        r.anchor as usize,
                        0,
                    );
                }
            }
        }
    }
    for group in buckets.iter() {
        for r in group {
            tile.body(r)?;
            tile.check_limit()?;
        }
    }
    let payload = tile.bytes.len() as u32;
    put(&mut tile.bytes, 0, payload);
    let checksum = crc32c::crc32c(&tile.bytes);
    word(&mut tile.bytes, checksum);
    Ok((tile.bytes, tile.anchors, tile.tables, tile.common_scratch))
}

impl<'a, S: TileSource<'a>> TileEncoder<'a, S> {
    #[inline]
    fn check_limit(&self) -> Result<()> {
        ensure!(
            self.bytes.len() < MAX_TILE_BYTES,
            "tile {} exceeds 1 GiB format limit",
            self.tip
        );
        Ok(())
    }

    fn index(&mut self, records: &mut [Record]) -> Result<()> {
        // Preserve the busiest exact masks. Low-frequency masks share a root
        // whose union may admit extra candidates but cannot hide a match.
        let limit = usize::from(MAX_KEY_INDEXES);
        let mut sizes: Vec<_> = records
            .chunk_by(|a, b| a.categories == b.categories)
            .map(|group| (Reverse(group.len()), group[0].categories))
            .collect();
        if sizes.len() > limit {
            sizes.select_nth_unstable(limit - 1);
            let tail = &sizes[limit - 1..];
            let union = tail.iter().fold(0, |mask, (_, bits)| mask | bits);
            let mut keep: Vec<_> = sizes[..limit - 1].iter().map(|&(_, mask)| mask).collect();
            keep.sort_unstable();
            for r in records.iter_mut() {
                if keep.binary_search(&r.categories).is_err() {
                    r.categories = union;
                }
            }
            records.sort_unstable_by_key(|r| (r.categories, r.spatial_order, r.id));
        }
        // Reorder only within a single Hilbert leaf, preserving all branch bounds.
        let leaf_size = self.leaf_size;
        let branch_fanout = self.branch_fanout;
        for group in records.chunk_by_mut(|a, b| a.categories == b.categories) {
            for nearby in group.chunks_mut(leaf_size) {
                nearby.sort_unstable_by_key(|r| {
                    (
                        self.tag_sets[r.tags as usize].value_order,
                        r.tags,
                        r.spatial_order,
                        r.id,
                    )
                });
            }
        }
        let root = self.bytes.len();
        pointer(&mut self.bytes, 8 + records[0].index() * 4, root, 0);
        let same_mask = |a: &Record, b: &Record| a.categories == b.categories;
        let count = records.chunk_by(same_mask).count();
        self.bytes.resize(root + count * 8, 0);
        for (i, group) in records.chunk_by_mut(same_mask).enumerate() {
            let slot = root + i * 8;
            let start = self.bytes.len();
            pointer(&mut self.bytes, slot, start, u32::from(i + 1 == count));
            put(&mut self.bytes, slot + 4, group[0].categories);
            let mut capacity = leaf_size;
            while group.len().div_ceil(capacity) > branch_fanout {
                capacity *= branch_fanout;
            }
            self.branches(group, capacity)?;
        }
        Ok(())
    }

    // Emit pointers towards the leaves in file order, including the final short branch.
    fn branches(&mut self, records: &mut [Record], capacity: usize) -> Result<()> {
        let base = self.bytes.len();
        let count = records.len().div_ceil(capacity);
        self.bytes.resize(base + 20 * count, 0);
        for (i, group) in records.chunks_mut(capacity).enumerate() {
            let slot = base + i * 20;
            let target = self.bytes.len();
            let flags = u32::from(i + 1 == count) | if capacity == self.leaf_size { 2 } else { 0 };
            pointer(&mut self.bytes, slot, target, flags);
            let mut bounds = group[0].bounds;
            for r in group.iter() {
                bounds[0] = bounds[0].min(r.bounds[0]);
                bounds[1] = bounds[1].min(r.bounds[1]);
                bounds[2] = bounds[2].max(r.bounds[2]);
                bounds[3] = bounds[3].max(r.bounds[3]);
            }
            for (j, value) in bounds.into_iter().enumerate() {
                put(&mut self.bytes, slot + 4 + j * 4, value as u32);
            }
            if capacity > self.leaf_size {
                self.branches(group, capacity / self.branch_fanout)?;
            } else {
                self.leaf(group);
            }
        }
        // Sibling leaves form a contiguous record stream. Follow them with a
        // second stream of tag tables in first-use order for this branch.
        if capacity == self.leaf_size {
            self.write_tables(records)?;
        }
        Ok(())
    }

    fn leaf(&mut self, records: &mut [Record]) {
        let len = records.len();
        for (i, r) in records.iter_mut().enumerate() {
            let node = r.id % 4 == 0;
            for coordinate in &r.bounds[..if node { 2 } else { 4 }] {
                word(&mut self.bytes, *coordinate as u32);
            }
            let anchor = self.bytes.len();
            r.anchor = anchor as u32;
            // Only features that can be targeted by a local link (way-node,
            // relation member, or relation parent) need an entry in `anchors`.
            if (r.flags & (4 | 16 | 32)) != 0 {
                self.anchors.insert(r.feat_idx, anchor);
            }
            let header = ((r.id as u64 >> 2) << 12) | u64::from(r.flags) | u64::from(i + 1 == len);
            self.bytes.extend(header.to_le_bytes());
            word(&mut self.bytes, 0); // tag table
            if !node || r.flags & 4 != 0 {
                word(&mut self.bytes, 0);
            }
        }
    }

    fn write_tables(&mut self, records: &[Record]) -> Result<()> {
        for r in records {
            let t = r.tags as usize;
            let (offset, local) = match self.tables[t] {
                Some(table) => table,
                None => {
                    let table = self.tags(self.tag_sets[t].tags);
                    self.tables[t] = Some(table);
                    table
                }
            };
            pointer(
                &mut self.bytes,
                r.anchor as usize + 8,
                offset,
                u32::from(local),
            );
        }
        align(&mut self.bytes); // the next branch or leaf uses two pointer flag bits
        self.check_limit()
    }

    fn tags(&mut self, tags: S::Tags) -> (usize, bool) {
        let mut local = std::mem::take(&mut self.local_scratch);
        let mut common = std::mem::take(&mut self.common_scratch);
        local.clear();
        common.clear();
        self.source.collect_tags(
            tags,
            &mut self.bytes,
            &mut self.strings,
            &mut local,
            &mut common,
        );
        // Local entries run backwards; their key words use a shared aligned origin.
        align(&mut self.bytes);
        // Scanning backward must visit uncommon keys alphabetically for GOQL
        // matchers that consume multiple local-key predicates in one pass.
        if local.len() > 1 {
            local.sort_unstable_by(|a, b| b.0.cmp(a.0));
        }
        let table = self.bytes.len() + local.iter().map(|(_, _, v)| 4 + v.width()).sum::<usize>();
        for (i, (_, key, value)) in local.iter().enumerate() {
            value.write(&mut self.bytes);
            word(
                &mut self.bytes,
                (delta(table & !3, *key) * 2) as u32 | value.kind() | if i == 0 { 4 } else { 0 },
            );
        }
        if common.len() > 1 {
            common.sort_unstable_by_key(|&(k, _)| k);
        }
        if common.is_empty() {
            word(&mut self.bytes, 0x8001);
        }
        for (i, (code, value)) in common.iter().enumerate() {
            let flags = value.kind() as u16 | if i + 1 == common.len() { 0x8000 } else { 0 };
            self.bytes.extend((code << 2 | flags).to_le_bytes());
            value.write(&mut self.bytes);
        }
        let has_local = !local.is_empty();
        self.local_scratch = local;
        self.common_scratch = common;
        (table, has_local)
    }

    fn body(&mut self, r: &Record) -> Result<()> {
        let anchor = r.anchor as usize;
        align(&mut self.bytes);
        let parents = if r.flags & 4 != 0 {
            let links = self.source.parent_links(r);
            debug_assert!(!links.is_empty());
            let targets = links
                .iter()
                .map(|&parent_fi| resolve_target(&self.anchors, &self.source, parent_fi))
                .collect::<Result<Vec<_>>>()?;
            let start = self.bytes.len();
            write_link_targets_into(&mut self.bytes, &targets, false);
            Some(start)
        } else {
            None
        };
        match r.id % 4 {
            0 => {
                if let Some(p) = parents {
                    pointer(&mut self.bytes, anchor + 12, p, 0);
                }
            }
            1 => {
                let fnodes = self.source.way_fnodes(r);
                if !fnodes.is_empty() {
                    let targets = fnodes
                        .iter()
                        .map(|&node_fi| resolve_target(&self.anchors, &self.source, node_fi))
                        .collect::<Result<Vec<_>>>()?;
                    write_link_targets_into(&mut self.bytes, &targets, true);
                }
                self.body_pointer(anchor, parents);
                self.source.append_way_coords(r, &mut self.bytes);
            }
            _ => {
                let mut members = Vec::new();
                self.source.push_rel_members(
                    r,
                    &mut self.bytes,
                    &mut self.strings,
                    &self.anchors,
                    &mut members,
                )?;
                align(&mut self.bytes);
                self.body_pointer(anchor, parents);
                write_members(&mut self.bytes, &members);
            }
        }
        Ok(())
    }

    fn body_pointer(&mut self, anchor: usize, parents: Option<usize>) {
        if let Some(p) = parents {
            let pos = self.bytes.len();
            word(&mut self.bytes, delta(pos, p) as u32);
        }
        let body = self.bytes.len();
        pointer(&mut self.bytes, anchor + 12, body, 0);
    }
}

struct DatasetSource<'a> {
    dataset: &'a BuiltDataset,
    placement: &'a Placement,
}

impl<'a> TileSource<'a> for DatasetSource<'a> {
    type StrKey = u32;
    type Tags = &'a [(u32, u32)];

    fn write_local_strings(
        &self,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<u32, usize>,
        tag_sets: &[TagSet<&'a [(u32, u32)]>],
    ) {
        let meta = &self.dataset.str_meta;
        // A local key's relative pointer has flag bits and needs alignment.
        // Write keys first so a spelling shared by a key and a value is aligned.
        for set in tag_sets {
            for &(key, _) in set.tags {
                if !meta[key as usize].has_key_code() {
                    intern_aligned(bytes, strings, key, self.dataset.strings.get(key));
                }
            }
        }
        // Value pointers are byte offsets. Pack their text outside the index
        // so a dictionary-only query can stream over records and tables.
        for set in tag_sets {
            for &(_, value) in set.tags {
                let m = meta[value as usize];
                if !m.has_dict_code() && m.number_kind == 0 && !strings.contains_key(&value) {
                    let offset = bytes.len();
                    string(bytes, self.dataset.strings.get(value));
                    strings.insert(value, offset);
                }
            }
        }
        align(bytes);
    }

    fn collect_tags(
        &self,
        tags: &'a [(u32, u32)],
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<u32, usize>,
        local: &mut Vec<(&'a str, usize, Value)>,
        common: &mut Vec<(u16, Value)>,
    ) {
        let meta = &self.dataset.str_meta;
        for &(key_id, val_id) in tags {
            let vm = meta[val_id as usize];
            let value = if vm.has_dict_code() {
                Value::Global(vm.dict_code)
            } else if let Some(n) = vm.number_value() {
                n
            } else {
                Value::Text(intern_aligned(
                    bytes,
                    strings,
                    val_id,
                    self.dataset.strings.get(val_id),
                ))
            };
            let km = meta[key_id as usize];
            if km.has_key_code() {
                common.push((km.key_code, value));
            } else {
                let s = self.dataset.strings.get(key_id);
                local.push((s, intern_aligned(bytes, strings, key_id, s), value));
            }
        }
    }

    #[inline]
    fn foreign_target(&self, feat_idx: u32) -> Result<(u32, u32)> {
        let i = feat_idx as usize;
        let tex = self.placement.tex(i);
        ensure!(
            tex != u32::MAX,
            "missing export index for foreign target {}",
            self.dataset.feature(i).obj_id
        );
        Ok((self.placement.home_tip(i), tex))
    }

    #[inline]
    fn parent_links(&self, r: &Record) -> &[u32] {
        self.dataset.parent_links(r.feat_idx as usize)
    }

    #[inline]
    fn way_fnodes(&self, r: &Record) -> &[u32] {
        self.dataset.way_fnodes(r.feat_idx as usize)
    }

    #[inline]
    fn append_way_coords(&self, r: &Record, dst: &mut Vec<u8>) {
        self.dataset.append_way_coords(r.feat_idx as usize, dst);
    }

    fn push_rel_members(
        &self,
        r: &Record,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<u32, usize>,
        anchors: &FxHashMap<u32, usize>,
        out: &mut Vec<(Target, Role)>,
    ) -> Result<()> {
        let raw = self.dataset.rel_members(r.feat_idx as usize);
        out.reserve(raw.len());
        for &(child_fi, role_id) in raw {
            let rm = self.dataset.str_meta[role_id as usize];
            let role = if rm.has_dict_code() {
                Role::Code(rm.dict_code)
            } else {
                Role::Local(intern_aligned(
                    bytes,
                    strings,
                    role_id,
                    self.dataset.strings.get(role_id),
                ))
            };
            out.push((resolve_target(anchors, self, child_fi)?, role));
        }
        Ok(())
    }
}

pub(super) fn tile_into(
    dataset: &BuiltDataset,
    placement: &Placement,
    tile_idx: usize,
    tip: u32,
    branch_fanout: usize,
    leaf_size: usize,
    reuse_buf: Vec<u8>,
) -> Result<Vec<u8>> {
    let entries = placement.tile_slice(tile_idx);
    let mut tag_numbers = FxHashMap::<&[(u32, u32)], usize>::default();
    let mut tag_sets: Vec<TagSet<&[(u32, u32)]>> = Vec::new();
    let mut buckets: [Vec<Record>; 4] = Default::default();
    let mut export_count = 0usize;

    for &(feat_idx, dup) in entries {
        let fi = feat_idx as usize;
        let f = dataset.feature(fi);
        let slice = dataset.feature_tags(&f);
        let tags = if let Some(&n) = tag_numbers.get(slice) {
            n
        } else {
            let categories = tag_categories(slice, &dataset.str_meta);
            let value_order = tag_value_order(slice, &dataset.str_meta, dataset.name_str_id);
            let n = tag_sets.len();
            tag_sets.push(TagSet {
                tags: slice,
                categories,
                value_order,
            });
            tag_numbers.insert(slice, n);
            n
        };
        let tex = if placement.home_tip(fi) == tip {
            placement.tex(fi)
        } else {
            u32::MAX
        };
        if tex != u32::MAX {
            export_count += 1;
        }
        let rec = Record {
            entry_idx: feat_idx,
            feat_idx,
            id: f.obj_id,
            flags: dataset.flags[fi] | dup,
            tex,
            tags: tags as u32,
            categories: tag_sets[tags].categories,
            spatial_order: spatial_order(f.bounds),
            bounds: f.bounds,
            anchor: 0,
        };
        buckets[rec.index()].push(rec);
    }
    drop(tag_numbers);

    let (bytes, _, _, _) = encode_tile_buckets(
        tip,
        entries.len(),
        export_count,
        DatasetSource { dataset, placement },
        &tag_sets,
        &mut buckets,
        branch_fanout,
        leaf_size,
        reuse_buf,
        FxHashMap::default(),
        Vec::new(),
        Vec::new(),
    )?;
    Ok(bytes)
}

fn write_members(bytes: &mut Vec<u8>, members: &[(Target, Role)]) {
    let (mut last_tip, mut last_tex) = (0x4000, 0x400);
    let mut last_role = Role::Code(0); // the initial role is the empty string
    for (i, &(target, role)) in members.iter().enumerate() {
        let changed_role = role != last_role;
        let flags = (i32::from(changed_role) << 2) | i32::from(i + 1 == members.len());
        let pos = bytes.len();
        match target {
            Target::Local(p) => word(bytes, ((delta(pos & !3, p) * 2) | flags) as u32),
            Target::Foreign { tip, tex } => {
                let changed_tile = tip != last_tip;
                tagged_delta(
                    bytes,
                    (tex - last_tex) << 5 | 2 | flags | (i32::from(changed_tile) << 3),
                    16,
                );
                if changed_tile {
                    tagged_delta(bytes, (tip - last_tip) << 1, 1);
                }
                (last_tip, last_tex) = (tip, tex);
            }
        }
        if changed_role {
            let pos = bytes.len();
            match role {
                Role::Code(c) => bytes.extend((c * 2 + 1).to_le_bytes()),
                Role::Local(p) => word(bytes, (delta(pos, p) * 2) as u32),
            }
            last_role = role;
        }
    }
}

// Foreign member references and changed tile numbers both have a signed
// 16-bit form and a 32-bit form selected by a low flag bit.
fn tagged_delta(bytes: &mut Vec<u8>, encoded: i32, wide_bit: i32) {
    if let Ok(narrow) = i16::try_from(encoded) {
        bytes.extend(narrow.to_le_bytes());
    } else {
        word(bytes, (encoded | wide_bit) as u32);
    }
}

#[derive(Clone, Copy)]
enum Target {
    Local(usize),
    Foreign { tip: i32, tex: i32 },
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Code(u16),
    Local(usize),
}
pub(super) enum Value {
    Narrow(u16),
    Global(u16),
    Wide(u32),
    Text(usize),
}
impl Value {
    fn kind(&self) -> u32 {
        match self {
            Self::Narrow(_) => 0,
            Self::Global(_) => 1,
            Self::Wide(_) => 2,
            Self::Text(_) => 3,
        }
    }
    fn width(&self) -> usize {
        2 + (self.kind() & 2) as usize
    }
    fn write(&self, bytes: &mut Vec<u8>) {
        match *self {
            Self::Narrow(v) | Self::Global(v) => bytes.extend(v.to_le_bytes()),
            Self::Wide(v) => word(bytes, v),
            Self::Text(p) => {
                let pos = bytes.len();
                word(bytes, delta(pos, p) as u32);
            }
        }
    }
}
pub(super) fn number(s: &str) -> Option<Value> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 || len > 12 {
        return None;
    }
    let negative = bytes[0] == b'-';
    let mut i = usize::from(negative);
    let int_start = i;
    let mut magnitude = 0u64;
    while i < len && bytes[i].is_ascii_digit() {
        magnitude = magnitude * 10 + u64::from(bytes[i] - b'0');
        i += 1;
    }
    let int_len = i - int_start;
    if int_len == 0 || (int_len > 1 && bytes[int_start] == b'0') {
        return None;
    }
    let scale = if i < len {
        if bytes[i] != b'.' {
            return None;
        }
        i += 1;
        let frac_start = i;
        while i < len && bytes[i].is_ascii_digit() {
            magnitude = magnitude * 10 + u64::from(bytes[i] - b'0');
            i += 1;
        }
        let frac_len = i - frac_start;
        if i != len || frac_len == 0 || frac_len > 3 {
            return None;
        }
        frac_len as u8
    } else {
        0
    };
    // Canonical TagValue::Number never formats zero with a leading minus sign.
    if negative && magnitude == 0 {
        return None;
    }
    let mantissa = if negative {
        if magnitude > 256 {
            return None;
        }
        -(magnitude as i32)
    } else {
        let max_mantissa = (1u64 << 30) - 257;
        if magnitude > max_mantissa {
            return None;
        }
        magnitude as i32
    };
    let n = (mantissa + 256) as u32;
    if scale == 0 && n <= 65535 {
        Some(Value::Narrow(n as u16))
    } else {
        Some(Value::Wide(n << 2 | u32::from(scale)))
    }
}

// ---------------------------------------------------------------------------
// Self-contained inline-feature tile encoder (zero disk I/O, zero StringPool)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) enum InlineRole<'a> {
    Code(u16),
    Local(&'a str),
}

#[derive(Clone, Copy)]
pub(super) struct InlineRelMember<'a> {
    pub child_feat_idx: u32,
    pub role: InlineRole<'a>,
}

pub(super) struct InlineFeature<'a> {
    pub feat_idx: u32,
    pub obj_id: i64,
    pub flags: u16,
    pub bounds: [i32; 4],
    pub tex: u32,
    pub tags: &'a [u8],
    pub way_coords: &'a [u8],
    pub way_fnodes: &'a [u32],
    pub parent_links: &'a [u32],
    pub rel_members: &'a [InlineRelMember<'a>],
}

struct InlineSource<'a, F: Fn(u32) -> Result<(u32, u32)>> {
    entries: &'a [InlineFeature<'a>],
    foreign_target: &'a F,
}

impl<'a, F: Fn(u32) -> Result<(u32, u32)>> TileSource<'a> for InlineSource<'a, F> {
    type StrKey = &'a str;
    type Tags = &'a [u8];

    fn write_local_strings(
        &self,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<&'a str, usize>,
        tag_sets: &[TagSet<&'a [u8]>],
    ) {
        for set in tag_sets {
            for (k, _) in EncodedTagIter::new(set.tags) {
                if let DecodedKey::Local(s) = k {
                    intern_aligned(bytes, strings, s, s);
                }
            }
        }
        for set in tag_sets {
            for (_, v) in EncodedTagIter::new(set.tags) {
                if let DecodedVal::Local(s) = v
                    && !strings.contains_key(s)
                {
                    let offset = bytes.len();
                    string(bytes, s);
                    strings.insert(s, offset);
                }
            }
        }
        align(bytes);
    }

    fn collect_tags(
        &self,
        tags: &'a [u8],
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<&'a str, usize>,
        local: &mut Vec<(&'a str, usize, Value)>,
        common: &mut Vec<(u16, Value)>,
    ) {
        for (k, v) in EncodedTagIter::new(tags) {
            let value = match v {
                DecodedVal::Global(c) => Value::Global(c),
                DecodedVal::Narrow(n) => Value::Narrow(n),
                DecodedVal::Wide(w) => Value::Wide(w),
                DecodedVal::Local(s) => Value::Text(intern_aligned(bytes, strings, s, s)),
            };
            match k {
                DecodedKey::Global(code) => common.push((code, value)),
                DecodedKey::Local(s) => {
                    local.push((s, intern_aligned(bytes, strings, s, s), value))
                }
            }
        }
    }

    #[inline]
    fn foreign_target(&self, feat_idx: u32) -> Result<(u32, u32)> {
        (self.foreign_target)(feat_idx)
    }

    #[inline]
    fn parent_links(&self, r: &Record) -> &[u32] {
        self.entries[r.entry_idx as usize].parent_links
    }

    #[inline]
    fn way_fnodes(&self, r: &Record) -> &[u32] {
        self.entries[r.entry_idx as usize].way_fnodes
    }

    #[inline]
    fn append_way_coords(&self, r: &Record, dst: &mut Vec<u8>) {
        dst.extend_from_slice(self.entries[r.entry_idx as usize].way_coords);
    }

    fn push_rel_members(
        &self,
        r: &Record,
        bytes: &mut Vec<u8>,
        strings: &mut FxHashMap<&'a str, usize>,
        anchors: &FxHashMap<u32, usize>,
        out: &mut Vec<(Target, Role)>,
    ) -> Result<()> {
        let entry = &self.entries[r.entry_idx as usize];
        out.reserve(entry.rel_members.len());
        for m in entry.rel_members {
            let role = match m.role {
                InlineRole::Code(c) => Role::Code(c),
                InlineRole::Local(s) => Role::Local(intern_aligned(bytes, strings, s, s)),
            };
            out.push((resolve_target(anchors, self, m.child_feat_idx)?, role));
        }
        Ok(())
    }
}

/// Reusable per-worker scratch buffers for `tile_from_inline_with_scratch`
/// (eliminates per-tile `Vec`/`FxHashMap` allocator churn across tens of thousands of tiles).
#[derive(Default)]
pub(super) struct InlineTileScratch {
    buckets: [Vec<Record>; 4],
    anchors: FxHashMap<u32, usize>,
    tables: Vec<Option<(usize, bool)>>,
    common_scratch: Vec<(u16, Value)>,
}

/// Encode one complete GOL tile in RAM from self-contained `InlineFeature`s
/// (zero disk I/O, zero global `StringPool`), reusing per-worker scratch buffers.
#[allow(clippy::too_many_arguments)]
pub(super) fn tile_from_inline_with_scratch<F: Fn(u32) -> Result<(u32, u32)>>(
    entries: &[InlineFeature<'_>],
    tip: u32,
    dict: &Dictionary,
    foreign_target: &F,
    branch_fanout: usize,
    leaf_size: usize,
    reuse_buf: Vec<u8>,
    scratch: &mut InlineTileScratch,
) -> Result<Vec<u8>> {
    let mut tag_numbers = FxHashMap::<&[u8], usize>::default();
    let mut tag_sets: Vec<TagSet<&[u8]>> = Vec::new();
    for b in &mut scratch.buckets {
        b.clear();
    }

    let mut export_count = 0usize;
    for (ei, f) in entries.iter().enumerate() {
        let tags = if let Some(&n) = tag_numbers.get(f.tags) {
            n
        } else {
            let categories = encoded_tag_categories(f.tags, dict);
            let value_order = encoded_tag_value_order(f.tags, dict);
            let n = tag_sets.len();
            tag_sets.push(TagSet {
                tags: f.tags,
                categories,
                value_order,
            });
            tag_numbers.insert(f.tags, n);
            n
        };
        if f.tex != u32::MAX {
            export_count += 1;
        }
        let rec = Record {
            id: f.obj_id,
            spatial_order: spatial_order(f.bounds),
            bounds: f.bounds,
            entry_idx: ei as u32,
            feat_idx: f.feat_idx,
            tex: f.tex,
            tags: tags as u32,
            categories: tag_sets[tags].categories,
            anchor: 0,
            flags: f.flags,
        };
        scratch.buckets[rec.index()].push(rec);
    }
    drop(tag_numbers);

    let (bytes, anchors, tables, common_scratch) = encode_tile_buckets(
        tip,
        entries.len(),
        export_count,
        InlineSource {
            entries,
            foreign_target,
        },
        &tag_sets,
        &mut scratch.buckets,
        branch_fanout,
        leaf_size,
        reuse_buf,
        std::mem::take(&mut scratch.anchors),
        std::mem::take(&mut scratch.tables),
        std::mem::take(&mut scratch.common_scratch),
    )?;
    scratch.anchors = anchors;
    scratch.tables = tables;
    scratch.common_scratch = common_scratch;
    Ok(bytes)
}

fn write_link_targets_into(bytes: &mut Vec<u8>, targets: &[Target], backwards: bool) {
    let len: usize = targets
        .iter()
        .map(|t| if matches!(t, Target::Local(_)) { 4 } else { 8 })
        .sum();
    let start = bytes.len();
    bytes.resize(start + len, 0);
    let mut cursor = if backwards { start + len } else { start };
    let (mut last_tip, mut last_tex) = (0x4000, 0x800);
    for (i, t) in targets.iter().enumerate() {
        let last = i32::from(i + 1 == targets.len());
        match *t {
            Target::Local(p) => {
                if backwards {
                    cursor -= 4;
                    let w = ((delta(cursor + 2, p) * 2) | last) as u32;
                    put(bytes, cursor, w.rotate_left(16));
                } else {
                    put(bytes, cursor, ((delta(cursor, p) * 2) | last) as u32);
                    cursor += 4;
                }
            }
            Target::Foreign { tip, tex } => {
                let w = ((tex - last_tex) << 4 | 14 | last) as u32;
                let d = (((tip - last_tip) * 2) | 1) as u32;
                if backwards {
                    cursor -= 8;
                    put(bytes, cursor, d.rotate_left(16));
                    put(bytes, cursor + 4, w.rotate_left(16));
                } else {
                    put(bytes, cursor, w);
                    put(bytes, cursor + 4, d);
                    cursor += 8;
                }
                (last_tip, last_tex) = (tip, tex);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_parser_matches_canonical_tag_value_round_trip() {
        let cases = [
            "",
            "-",
            "+",
            ".",
            "-.",
            "0.",
            "1.",
            ".5",
            "-.5",
            "0",
            "-0",
            "00",
            "01",
            "-01",
            "-0.0",
            "0.0",
            "0.00",
            "0.000",
            "0.0000",
            "-0.1",
            "-0.01",
            "-0.001",
            "-0.256",
            "-0.257",
            "-256",
            "-257",
            "65279",
            "65280",
            "1073741567",
            "1073741568",
            "1073741.567",
            "1073741.568",
            "12.34",
            "12.340",
            "12.3456",
            "+12",
            "1e3",
            "123456789012",
            "1234567890123",
            "00.5",
            "-00.5",
            "3.4",
            "100",
            "-1",
        ];
        for s in cases {
            let reference = (|| -> Option<(u8, u32)> {
                if !matches!(s.as_bytes().first(), Some(b'0'..=b'9' | b'-')) {
                    return None;
                }
                let (integer, fraction) = s.split_once('.').unwrap_or((s, ""));
                if s.len() > 12 || fraction.len() > 3 || s.starts_with('+') || s.ends_with('.') {
                    return None;
                }
                let scale = fraction.len() as u8;
                let mantissa: i32 = format!("{integer}{fraction}").parse().ok()?;
                let n = u32::try_from(mantissa.checked_add(256)?).ok()?;
                if n >= 1 << 30 || (crate::TagValue::Number { mantissa, scale }).to_string() != s {
                    return None;
                }
                if scale == 0 && n <= 65535 {
                    Some((0, n))
                } else {
                    Some((2, n << 2 | u32::from(scale)))
                }
            })();
            let actual = number(s).map(|v| match v {
                Value::Narrow(n) => (0, u32::from(n)),
                Value::Wide(w) => (2, w),
                _ => unreachable!(),
            });
            assert_eq!(actual, reference, "case {s:?}");
        }
    }

    #[test]
    fn hilbert_order_visits_adjacent_cells_across_the_coordinate_range() {
        let mut cells = Vec::new();
        for x in 0..8i32 {
            for y in 0..8i32 {
                let coordinate = |cell: i32| ((cell as u32) << 29 ^ (1 << 31)) as i32;
                let (px, py) = (coordinate(x), coordinate(y));
                cells.push((spatial_order([px, py, px, py]), x, y));
            }
        }
        cells.sort_unstable();
        for pair in cells.windows(2) {
            let [(_, x1, y1), (_, x2, y2)] = pair else {
                unreachable!()
            };
            assert_eq!(x1.abs_diff(*x2) + y1.abs_diff(*y2), 1);
        }
    }

    #[test]
    fn foreign_members_use_implicit_roles_tiles_and_signed_deltas() {
        let mut bytes = Vec::new();
        write_members(
            &mut bytes,
            &[
                (
                    Target::Foreign {
                        tip: 0x4000,
                        tex: 0x400,
                    },
                    Role::Code(0),
                ),
                (
                    Target::Foreign {
                        tip: 0x4000,
                        tex: 0x401,
                    },
                    Role::Code(5),
                ),
                (
                    Target::Foreign {
                        tip: 0x4001,
                        tex: 0x400,
                    },
                    Role::Code(5),
                ),
                (
                    Target::Foreign {
                        tip: 0x9000,
                        tex: 0x8400,
                    },
                    Role::Code(0),
                ),
            ],
        );
        let mut expected = Vec::new();
        for w in [2i16, 38, 11, -22, 2] {
            expected.extend(w.to_le_bytes());
        }
        expected.extend(((0x8000i32 << 5) | 31).to_le_bytes());
        expected.extend(((0x4fffi32 << 1) | 1).to_le_bytes());
        expected.extend(1u16.to_le_bytes());
        assert_eq!(bytes, expected);
    }
}
