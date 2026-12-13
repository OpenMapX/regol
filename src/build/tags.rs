//! Compact dictionary-coded + inline-local binary tag encoding.
//!
//! Eliminates the multi-gigabyte global `StringPool` and `str_meta` array in
//! bounded-RAM builds: every tag is encoded immediately using the finalized
//! <=32,768-word `Dictionary`, numeric tag classification, and inline UTF-8
//! only for non-dictionary local strings.
//!
//! Wire format of one encoded tag list (total byte length stored externally):
//!   Repeated `(key, value)` pairs:
//!     Key:
//!       - `u16` with bit 0 = 1: global key code = `word >> 1` (`1..8191`)
//!       - `u16` with bit 0 = 0: local UTF-8 key of length `len = word >> 1` (`0..=32767`),
//!         followed by `len` UTF-8 bytes
//!     Value:
//!       - `u8 < 0x80`: high byte of 2-byte big-endian global dict code `((b0 as u16) << 8) | b1` (`0..32768`)
//!       - `u8 == 0x80`: `Value::Narrow(u16)` (2 LE bytes)
//!       - `u8 == 0x81`: `Value::Wide(u32)` (4 LE bytes)
//!       - `0x82..=0xFE`: short inline UTF-8 local string of length `b0 - 0x82` (`0..=124`),
//!         followed by `len` UTF-8 bytes
//!       - `u8 == 0xFF`: long inline UTF-8 local string: `u16` LE length (`0..=32767`),
//!         followed by `len` UTF-8 bytes
use super::{
    dictionary::Dictionary,
    encode::{Value, number},
    strings::{
        AREA_KEY_AREA, AREA_KEY_NONE, AREA_KEY_TYPE, AVAL_NO, AVAL_TYPE, AVAL_YES,
        classify_area_key, classify_area_val, matches_area_rule,
    },
};

const VAL_NARROW: u8 = 0x80;
const VAL_WIDE: u8 = 0x81;
const VAL_SHORT_LOCAL_BASE: u8 = 0x82;
const VAL_SHORT_LOCAL_MAX: usize = 0xFE - 0x82; // 124 bytes
const VAL_LONG_LOCAL: u8 = 0xFF;

#[derive(Clone, Copy)]
pub(super) enum DecodedKey<'a> {
    Global(u16),
    Local(&'a str),
}

#[derive(Clone, Copy)]
pub(super) enum DecodedVal<'a> {
    Global(u16),
    Narrow(u16),
    Wide(u32),
    Local(&'a str),
}

/// Encode one tag key into `out` using `dict`.
#[inline]
pub(super) fn encode_key_bytes(out: &mut Vec<u8>, key: &str, dict: &Dictionary) {
    if let Some(code) = dict.key_code(key) {
        out.extend_from_slice(&((code << 1) | 1).to_le_bytes());
    } else {
        debug_assert!(key.len() <= 32767);
        out.extend_from_slice(&((key.len() as u16) << 1).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
    }
}

/// Encode one tag value into `out` using `dict`.
#[inline]
pub(super) fn encode_val_bytes(out: &mut Vec<u8>, val: &str, dict: &Dictionary) {
    if let Some(code) = dict.code(val) {
        debug_assert!(code < 32768);
        out.push((code >> 8) as u8);
        out.push(code as u8);
    } else if let Some(num) = number(val) {
        match num {
            Value::Narrow(n) => {
                out.push(VAL_NARROW);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Value::Wide(w) => {
                out.push(VAL_WIDE);
                out.extend_from_slice(&w.to_le_bytes());
            }
            _ => unreachable!(),
        }
    } else if val.len() <= VAL_SHORT_LOCAL_MAX {
        out.push(VAL_SHORT_LOCAL_BASE + val.len() as u8);
        out.extend_from_slice(val.as_bytes());
    } else {
        debug_assert!(val.len() <= 32767);
        out.push(VAL_LONG_LOCAL);
        out.extend_from_slice(&(val.len() as u16).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    }
}

/// Append one `(key, value)` tag into `out` using `dict`.
#[inline]
pub(super) fn encode_tag(out: &mut Vec<u8>, key: &str, val: &str, dict: &Dictionary) {
    encode_key_bytes(out, key, dict);
    encode_val_bytes(out, val, dict);
}

/// Iterate decoded `(DecodedKey, DecodedVal)` pairs over an encoded tag byte slice.
pub(super) struct EncodedTagIter<'a> {
    buf: &'a [u8],
}

impl<'a> EncodedTagIter<'a> {
    #[inline]
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }
}

impl<'a> Iterator for EncodedTagIter<'a> {
    type Item = (DecodedKey<'a>, DecodedVal<'a>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.buf.is_empty() {
            return None;
        }
        let kw = u16::from_le_bytes([self.buf[0], self.buf[1]]);
        self.buf = &self.buf[2..];
        let key = if (kw & 1) != 0 {
            DecodedKey::Global(kw >> 1)
        } else {
            let len = (kw >> 1) as usize;
            let s = std::str::from_utf8(&self.buf[..len]).expect("encoded local key utf8");
            self.buf = &self.buf[len..];
            DecodedKey::Local(s)
        };
        let b0 = self.buf[0];
        let val = if b0 < 0x80 {
            let code = (u16::from(b0) << 8) | u16::from(self.buf[1]);
            self.buf = &self.buf[2..];
            DecodedVal::Global(code)
        } else if b0 == VAL_NARROW {
            let n = u16::from_le_bytes([self.buf[1], self.buf[2]]);
            self.buf = &self.buf[3..];
            DecodedVal::Narrow(n)
        } else if b0 == VAL_WIDE {
            let w = u32::from_le_bytes([self.buf[1], self.buf[2], self.buf[3], self.buf[4]]);
            self.buf = &self.buf[5..];
            DecodedVal::Wide(w)
        } else if b0 != VAL_LONG_LOCAL {
            let len = (b0 - VAL_SHORT_LOCAL_BASE) as usize;
            let s = std::str::from_utf8(&self.buf[1..1 + len]).expect("encoded local val utf8");
            self.buf = &self.buf[1 + len..];
            DecodedVal::Local(s)
        } else {
            let len = u16::from_le_bytes([self.buf[1], self.buf[2]]) as usize;
            let s = std::str::from_utf8(&self.buf[3..3 + len]).expect("encoded local val utf8");
            self.buf = &self.buf[3 + len..];
            DecodedVal::Local(s)
        };
        Some((key, val))
    }
}

/// Count number of tags in an encoded tag slice.
#[inline]
pub(super) fn count_encoded_tags(buf: &[u8]) -> u32 {
    EncodedTagIter::new(buf).count() as u32
}

/// Compute GOL category bitmask directly from an encoded tag slice.
#[inline]
pub(super) fn encoded_tag_categories(buf: &[u8], dict: &Dictionary) -> u32 {
    let mut mask = 0u32;
    for (k, _) in EncodedTagIter::new(buf) {
        if let DecodedKey::Global(code) = k {
            mask |= dict.category_bit_by_code(code);
        }
    }
    mask
}

/// Compute leading indexed key/value sort key directly from an encoded tag slice.
#[inline]
pub(super) fn encoded_tag_value_order(buf: &[u8], dict: &Dictionary) -> u32 {
    let name_code = dict.name_code();
    let mut best = u32::MAX;
    for (k, v) in EncodedTagIter::new(buf) {
        let DecodedKey::Global(kcode) = k else {
            continue;
        };
        if Some(kcode) == name_code {
            continue;
        }
        let bit = dict.category_bit_by_code(kcode);
        if bit == 0 {
            continue;
        }
        let vcode = match v {
            DecodedVal::Global(c) => u32::from(c),
            _ => u32::from(u16::MAX),
        };
        let order = (bit.trailing_zeros() << 16) | vcode;
        if order < best {
            best = order;
        }
    }
    best
}

#[inline]
fn key_rule(k: DecodedKey<'_>, dict: &Dictionary) -> u8 {
    match k {
        DecodedKey::Global(code) => dict.area_key_rule_by_code(code),
        DecodedKey::Local(s) => classify_area_key(s),
    }
}

#[inline]
fn val_flags_and_is_text(v: DecodedVal<'_>, dict: &Dictionary) -> (u16, bool) {
    match v {
        DecodedVal::Global(code) => (dict.area_val_flags_by_code(code), true),
        DecodedVal::Local(s) => (classify_area_val(s), true),
        DecodedVal::Narrow(_) | DecodedVal::Wide(_) => (0, false),
    }
}

/// Exact `area_way` classification directly over encoded tags (zero string pool).
#[inline]
pub(super) fn area_way_encoded(buf: &[u8], dict: &Dictionary) -> bool {
    for (k, v) in EncodedTagIter::new(buf) {
        if key_rule(k, dict) == AREA_KEY_AREA {
            let (vf, _) = val_flags_and_is_text(v, dict);
            if (vf & AVAL_NO) != 0 {
                return false;
            }
            if (vf & AVAL_YES) != 0 {
                return true;
            }
            break;
        }
    }
    has_area_tag_encoded(buf, dict)
}

#[inline]
fn has_area_tag_encoded(buf: &[u8], dict: &Dictionary) -> bool {
    for (k, v) in EncodedTagIter::new(buf) {
        let rule = key_rule(k, dict);
        if rule == AREA_KEY_NONE {
            continue;
        }
        let (vf, is_text) = val_flags_and_is_text(v, dict);
        if !is_text || (vf & AVAL_NO) != 0 {
            continue;
        }
        if matches_area_rule(rule, vf) {
            return true;
        }
    }
    false
}

/// Exact `relation_is_area` classification directly over encoded tags.
#[inline]
pub(super) fn relation_is_area_encoded(buf: &[u8], dict: &Dictionary) -> bool {
    for (k, v) in EncodedTagIter::new(buf) {
        if key_rule(k, dict) == AREA_KEY_TYPE {
            let (vf, _) = val_flags_and_is_text(v, dict);
            return (vf & AVAL_TYPE) != 0;
        }
    }
    has_area_tag_encoded(buf, dict)
}

/// Update or append `geodesk:missing_members=<missing>` into an encoded tag buffer.
pub(super) fn with_missing_members_encoded(
    src: &[u8],
    missing: u64,
    dict: &Dictionary,
    out: &mut Vec<u8>,
) {
    out.clear();
    let missing_code = dict
        .key_code("geodesk:missing_members")
        .expect("geodesk:missing_members is always a required dictionary word");
    let val_str = missing.to_string();
    let mut replaced = false;
    let mut iter = EncodedTagIter::new(src);
    loop {
        let pair_start = src.len() - iter.buf.len();
        let Some((k, _)) = iter.next() else {
            break;
        };
        let pair_end = src.len() - iter.buf.len();
        if !replaced && matches!(k, DecodedKey::Global(c) if c == missing_code) {
            encode_tag(out, "geodesk:missing_members", &val_str, dict);
            replaced = true;
        } else {
            out.extend_from_slice(&src[pair_start..pair_end]);
        }
    }
    if !replaced {
        encode_tag(out, "geodesk:missing_members", &val_str, dict);
    }
}
