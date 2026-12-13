//! Compact string interning arena, precomputed per-string GOL metadata, and
//! a fast deterministic non-cryptographic hasher for internal builder maps.
use super::encode::Value;
use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
};

/// Fast deterministic Fx-style hasher for internal integer and slice maps.
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.mix(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.mix(u64::from(word));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes(bytes[..2].try_into().unwrap());
            self.mix(u64::from(word));
            bytes = &bytes[2..];
        }
        if let Some(&byte) = bytes.first() {
            self.mix(u64::from(byte));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub(super) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(super) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(super) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

#[inline]
fn hash_str(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(bytes);
    h.finish()
}

/// Dense string interner backed by a single contiguous UTF-8 buffer.
///
/// Each distinct string receives a dense `u32` ID (`0..len()`).
pub(super) struct StringPool {
    bytes: String,
    offsets: Vec<usize>,
    hashes: Vec<u64>,
    table: Vec<u32>, // open-addressing slots storing (id + 1), 0 = empty
}

impl StringPool {
    pub(super) fn new() -> Self {
        Self {
            bytes: String::new(),
            offsets: vec![0],
            hashes: Vec::new(),
            table: vec![0; 64],
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.hashes.len()
    }

    #[inline]
    pub(super) fn get(&self, id: u32) -> &str {
        let i = id as usize;
        &self.bytes[self.offsets[i]..self.offsets[i + 1]]
    }

    #[inline]
    fn slot_index(hash: u64, table_len: usize) -> usize {
        // Fibonacci top-bit mixing spreads short ASCII keys evenly across buckets.
        let shift = 64 - table_len.trailing_zeros();
        (hash.wrapping_mul(FX_SEED) >> shift) as usize
    }

    pub(super) fn find(&self, s: &str) -> Option<u32> {
        let hash = hash_str(s.as_bytes());
        let mask = self.table.len() - 1;
        let mut slot = Self::slot_index(hash, self.table.len());
        loop {
            let entry = self.table[slot];
            if entry == 0 {
                return None;
            }
            let id = entry - 1;
            if self.hashes[id as usize] == hash && self.get(id) == s {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Intern `s`, returning `(id, is_new)`.
    pub(super) fn intern_ex(&mut self, s: &str) -> (u32, bool) {
        let hash = hash_str(s.as_bytes());
        let mask = self.table.len() - 1;
        let mut slot = Self::slot_index(hash, self.table.len());
        loop {
            let entry = self.table[slot];
            if entry == 0 {
                break;
            }
            let id = entry - 1;
            if self.hashes[id as usize] == hash && self.get(id) == s {
                return (id, false);
            }
            slot = (slot + 1) & mask;
        }
        let id = self.hashes.len() as u32;
        self.bytes.push_str(s);
        self.offsets.push(self.bytes.len());
        self.hashes.push(hash);
        if (self.hashes.len() * 4) >= (self.table.len() * 3) {
            self.grow();
        } else {
            self.table[slot] = id + 1;
        }
        (id, true)
    }

    #[inline]
    pub(super) fn intern(&mut self, s: &str) -> u32 {
        self.intern_ex(s).0
    }

    fn grow(&mut self) {
        let new_cap = (self.table.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut table = vec![0u32; new_cap];
        for (id, &hash) in self.hashes.iter().enumerate() {
            let mut slot = Self::slot_index(hash, new_cap);
            while table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            table[slot] = id as u32 + 1;
        }
        self.table = table;
    }

    /// Free the hash table once no further interning is needed.
    pub(super) fn shrink_lookup(&mut self) {
        self.hashes = Vec::new();
        self.table = Vec::new();
    }
}

pub(super) const AREA_KEY_NONE: u8 = 0;
const AREA_KEY_ALWAYS: u8 = 1;
pub(super) const AREA_KEY_TYPE: u8 = 2;
const AREA_KEY_NATURAL: u8 = 3;
const AREA_KEY_AEROWAY: u8 = 4;
const AREA_KEY_WATERWAY: u8 = 5;
const AREA_KEY_HIGHWAY: u8 = 6;
const AREA_KEY_RAILWAY: u8 = 7;
const AREA_KEY_POWER: u8 = 8;
const AREA_KEY_BARRIER: u8 = 9;
const AREA_KEY_MAN_MADE: u8 = 10;
pub(super) const AREA_KEY_AREA: u8 = 11;

pub(super) const AVAL_NO: u16 = 1 << 0;
pub(super) const AVAL_YES: u16 = 1 << 1;
pub(super) const AVAL_TYPE: u16 = 1 << 2;
const AVAL_NATURAL_EXCL: u16 = 1 << 3;
const AVAL_AEROWAY_EXCL: u16 = 1 << 4;
const AVAL_WATERWAY: u16 = 1 << 5;
const AVAL_HIGHWAY: u16 = 1 << 6;
const AVAL_RAILWAY: u16 = 1 << 7;
const AVAL_POWER: u16 = 1 << 8;
const AVAL_BARRIER: u16 = 1 << 9;
const AVAL_MAN_MADE_EXCL: u16 = 1 << 10;

#[inline]
pub(super) fn matches_area_rule(rule: u8, vf: u16) -> bool {
    match rule {
        AREA_KEY_ALWAYS | AREA_KEY_AREA => true,
        AREA_KEY_TYPE => (vf & AVAL_TYPE) != 0,
        AREA_KEY_NATURAL => (vf & AVAL_NATURAL_EXCL) == 0,
        AREA_KEY_AEROWAY => (vf & AVAL_AEROWAY_EXCL) == 0,
        AREA_KEY_WATERWAY => (vf & AVAL_WATERWAY) != 0,
        AREA_KEY_HIGHWAY => (vf & AVAL_HIGHWAY) != 0,
        AREA_KEY_RAILWAY => (vf & AVAL_RAILWAY) != 0,
        AREA_KEY_POWER => (vf & AVAL_POWER) != 0,
        AREA_KEY_BARRIER => (vf & AVAL_BARRIER) != 0,
        AREA_KEY_MAN_MADE => (vf & AVAL_MAN_MADE_EXCL) == 0,
        _ => false,
    }
}

#[inline]
pub(super) fn classify_area_key(word: &str) -> u8 {
    match word {
        "building" | "building:part" | "landuse" | "leisure" | "amenity" | "shop" | "tourism"
        | "historic" | "office" | "place" | "area:highway" | "military" | "public_transport"
        | "craft" | "boundary" | "golf" | "indoor" | "ruins" => AREA_KEY_ALWAYS,
        "area" => AREA_KEY_AREA,
        "type" => AREA_KEY_TYPE,
        "natural" => AREA_KEY_NATURAL,
        "aeroway" => AREA_KEY_AEROWAY,
        "waterway" => AREA_KEY_WATERWAY,
        "highway" => AREA_KEY_HIGHWAY,
        "railway" => AREA_KEY_RAILWAY,
        "power" => AREA_KEY_POWER,
        "barrier" => AREA_KEY_BARRIER,
        "man_made" => AREA_KEY_MAN_MADE,
        _ => AREA_KEY_NONE,
    }
}

#[inline]
pub(super) fn classify_area_val(word: &str) -> u16 {
    match word {
        "no" => AVAL_NO,
        "yes" => AVAL_YES,
        "multipolygon" | "boundary" => AVAL_TYPE,
        "coastline" | "cliff" | "ridge" | "arete" | "tree_row" => AVAL_NATURAL_EXCL,
        "taxiway" => AVAL_AEROWAY_EXCL,
        "riverbank" | "dock" | "boatyard" | "dam" => AVAL_WATERWAY,
        "services" | "rest_area" | "escape" | "elevator" => AVAL_HIGHWAY,
        "platform" | "station" | "turntable" | "roundhouse" => AVAL_RAILWAY,
        "plant" | "substation" | "generator" | "transformer" => AVAL_POWER,
        "hedge" | "city_wall" | "ditch" | "retaining_wall" | "wall" | "spikes" => AVAL_BARRIER,
        "cutline" | "embankment" | "pipeline" => AVAL_MAN_MADE_EXCL,
        _ => 0,
    }
}

/// Precomputed dictionary, numeric, and area-rule classification for a single
/// interned string (packed cleanly into 16 bytes).
#[derive(Clone, Copy)]
pub(super) struct StrMeta {
    /// Category index bitmask (`0` if not an indexed key).
    pub category_bit: u32,
    /// Numeric payload (`u16` for Narrow, `u32` for Wide).
    pub number_val: u32,
    /// Global dictionary code, or `u16::MAX` if not in the global dictionary.
    pub dict_code: u16,
    /// Global dictionary key code (`1..8191`), or `u16::MAX` if local key.
    pub key_code: u16,
    /// Precomputed area-value bitflags (`AVAL_*`).
    pub area_val_flags: u16,
    /// Pre-parsed numeric tag value kind: `0` = text, `1` = Narrow, `2` = Wide.
    pub number_kind: u8,
    /// Precomputed area-key rule (`AREA_KEY_*`).
    pub area_key_rule: u8,
}

impl StrMeta {
    #[inline]
    pub(super) fn number_value(self) -> Option<Value> {
        match self.number_kind {
            1 => Some(Value::Narrow(self.number_val as u16)),
            2 => Some(Value::Wide(self.number_val)),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn has_dict_code(self) -> bool {
        self.dict_code != u16::MAX
    }

    #[inline]
    pub(super) fn has_key_code(self) -> bool {
        self.key_code != u16::MAX
    }
}
