//! Choose frequently reused strings across the entire extract. Exact key counts
//! also tell us which spellings must fit in the smaller tag-key code space.
use super::{
    BuildOptions,
    encode::{Value, number},
    strings::{FxHashMap, StrMeta, StringPool, classify_area_key, classify_area_val},
};
use std::cmp::Reverse;

const KEY_LIMIT: usize = 8191; // key codes 1 through 8190
const STRING_LIMIT: usize = 32768; // also usable in a 15-bit relation role
// A GOL has 30 category bits. Related keys can safely share a bit: a
// candidate still has to satisfy the actual tag predicate.
const INDEX_GROUPS: &[&[&str]] = &[
    &["aerialway"],
    &["aeroway"],
    &["amenity"],
    &["boundary"],
    &["building"],
    &["building:part"],
    &["communication", "telecom"],
    &["craft"],
    &["emergency", "healthcare"],
    &["geological"],
    &["maxspeed"],
    &["highway"],
    &["historic"],
    &["industrial"],
    &["landuse"],
    &["leisure"],
    &["man_made"],
    &["military"],
    &["natural"],
    &["office"],
    &["place"],
    &["power"],
    &["railway"],
    &["route"],
    &["shop"],
    &["bridge", "tunnel"],
    &["tourism"],
    &["waterway"],
    &["name"],
    &["access"],
];

pub(super) struct Dictionary {
    pub words: Vec<String>,
    pub schema: Vec<(u16, u16)>,
    codes: FxHashMap<String, u16>,
    code_category: Vec<u32>,
    code_area_key: Vec<u8>,
    code_area_val: Vec<u16>,
    name_code: Option<u16>,
}

/// Bounded-memory per-worker string frequency counter for two-pass builds.
///
/// Tracks exact frequencies for all keys (OSM has ~100K-200K distinct keys
/// globally) and values, using an adaptive pruning threshold over value-only
/// entries that guarantees O(1) amortized insertion cost even on Planet (~300M
/// unique strings) while preserving all frequent values (well below the top-32K
/// dictionary cutoff) regardless of how many distinct keys exist.
pub(super) struct BoundedDictCounter {
    counts: FxHashMap<String, (u64, u64)>,
    prune_threshold: usize,
    value_cap: usize,
    min_val_uses: u64,
}

const DICT_COUNTER_PRUNE_THRESHOLD: usize = 128_000;

impl BoundedDictCounter {
    pub(super) fn new() -> Self {
        Self {
            counts: FxHashMap::with_capacity_and_hasher(16_384, Default::default()),
            prune_threshold: DICT_COUNTER_PRUNE_THRESHOLD,
            value_cap: DICT_COUNTER_PRUNE_THRESHOLD,
            min_val_uses: 1,
        }
    }

    fn prune_bounded(&mut self) {
        let key_entries = self.counts.values().filter(|&&(keys, _)| keys > 0).count();
        let val_target = self.value_cap * 3 / 4;
        // Budget value-only slots independently of distinct keys so a large key
        // vocabulary never pushes `min_val_uses` up to evict frequent values.
        while self.counts.len().saturating_sub(key_entries) >= val_target {
            let cut = self.min_val_uses;
            self.counts
                .retain(|_, &mut (keys, uses)| keys > 0 || uses > cut);
            if self.counts.len().saturating_sub(key_entries) < val_target {
                break;
            }
            self.min_val_uses = if self.min_val_uses < 4 {
                self.min_val_uses + 1
            } else {
                self.min_val_uses.saturating_mul(2)
            };
        }
        self.prune_threshold = key_entries.saturating_add(self.value_cap);
    }

    #[inline]
    pub(super) fn observe_counts(&mut self, s: &str, key_uses: u64, val_uses: u64) {
        let total = key_uses + val_uses;
        if total == 0 || !is_countable_word(s) {
            return;
        }
        if let Some(entry) = self.counts.get_mut(s) {
            entry.0 += key_uses;
            entry.1 += total;
            return;
        }
        if self.counts.len() >= self.prune_threshold {
            self.prune_bounded();
        }
        self.counts.insert(s.to_owned(), (key_uses, total));
    }

    pub(super) fn merge_from(&mut self, other: Self) {
        for (k, (keys, uses)) in other.counts {
            let entry = self.counts.entry(k).or_insert((0, 0));
            entry.0 += keys;
            entry.1 += uses;
        }
        self.value_cap = self.value_cap.max(DICT_COUNTER_PRUNE_THRESHOLD * 2);
        if self.counts.len() >= self.prune_threshold.saturating_add(self.value_cap) {
            self.prune_bounded();
        }
    }

    pub(super) fn merge_all(mut counters: Vec<Self>) -> Self {
        if counters.is_empty() {
            return Self::new();
        }
        while counters.len() > 1 {
            let mut next = Vec::with_capacity(counters.len().div_ceil(2));
            let mut it = counters.into_iter();
            let mut pairs = Vec::with_capacity(it.len() / 2);
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    pairs.push((a, b));
                } else {
                    next.push(a);
                }
            }
            let merged: Vec<Self> = std::thread::scope(|scope| {
                let handles: Vec<_> = pairs
                    .into_iter()
                    .map(|(mut a, b)| {
                        scope.spawn(move || {
                            a.merge_from(b);
                            a
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            next.extend(merged);
            counters = next;
        }
        counters.pop().unwrap()
    }

    pub(super) fn build_dictionary(self, options: BuildOptions) -> Dictionary {
        let mut pool = StringPool::new();
        let mut freqs = Vec::with_capacity(self.counts.len());
        for (word, freq) in self.counts {
            let (id, is_new) = pool.intern_ex(&word);
            debug_assert!(is_new && id as usize == freqs.len());
            freqs.push(freq);
        }
        Dictionary::build(&pool, &freqs, options)
    }
}

impl Dictionary {
    /// Build the global string dictionary and category schema from merged
    /// `(key_uses, total_uses)` frequency counts indexed by `StringPool` ID.
    pub(super) fn build(pool: &StringPool, freqs: &[(u64, u64)], options: BuildOptions) -> Self {
        let mut dictionary = Self {
            words: Vec::new(),
            schema: Vec::new(),
            codes: FxHashMap::default(),
            code_category: Vec::new(),
            code_area_key: Vec::new(),
            code_area_val: Vec::new(),
            name_code: None,
        };
        let mut masks: FxHashMap<u16, u32> = FxHashMap::default();
        for word in [
            "",
            "no",
            "yes",
            "outer",
            "inner",
            "geodesk:duplicate",
            "geodesk:orphan",
            "geodesk:missing_members",
        ] {
            dictionary.add(word.to_owned());
        }
        for (index, keys) in INDEX_GROUPS.iter().enumerate() {
            for &key in *keys {
                let code = dictionary.add(key.to_owned());
                dictionary.schema.push((code, index as u16 + 1));
                masks.insert(code, 1 << index);
            }
        }
        let required_words = dictionary.words.len();
        let mut optional_uses: Vec<u64> = Vec::new();

        // A spelling used even once as a key needs a key-sized code. Rank it
        // by all uses so a rare key such as "trunk" can still encode the
        // many highway=trunk values in the same file.
        let mut key_candidates: Vec<(u32, u64, u64)> = freqs
            .iter()
            .enumerate()
            .filter_map(|(id, &(keys, uses))| {
                (keys > 0 && uses >= 3).then_some((id as u32, keys, uses))
            })
            .collect();
        key_candidates.sort_unstable_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| pool.get(a.0).cmp(pool.get(b.0)))
        });
        key_candidates.truncate(8190);
        for (id, _, uses) in key_candidates {
            if dictionary.words.len() == KEY_LIMIT {
                break;
            }
            let before = dictionary.words.len();
            dictionary.add(pool.get(id).to_owned());
            if dictionary.words.len() > before {
                optional_uses.push(uses);
            }
        }

        let mut value_candidates: Vec<(u32, u64, u64)> = freqs
            .iter()
            .enumerate()
            .filter_map(|(id, &(keys, uses))| (uses >= 4).then_some((id as u32, keys, uses)))
            .collect();
        value_candidates.sort_unstable_by(|a, b| {
            Reverse(a.2)
                .cmp(&Reverse(b.2))
                .then_with(|| pool.get(a.0).cmp(pool.get(b.0)))
        });
        for (id, keys, uses) in value_candidates {
            if dictionary.words.len() >= STRING_LIMIT {
                break;
            }
            let word = pool.get(id);
            // Never promote a key spelling to a value-only code (issue #2).
            if (dictionary.words.len() < KEY_LIMIT || keys == 0)
                && match number(word) {
                    Some(Value::Wide(_)) => uses >= 300,
                    Some(_) => false,
                    None => true,
                }
            {
                let before = dictionary.words.len();
                dictionary.add(word.to_owned());
                if dictionary.words.len() > before {
                    optional_uses.push(uses);
                }
            }
        }

        if options.compact_dictionary {
            dictionary.compact(required_words, &optional_uses);
        }

        // A search for bridge:structure, for example, can prune roots via
        // the same bit as bridge. A subkey can also occur without its base.
        for (id, &(keys, _)) in freqs.iter().enumerate() {
            if keys == 0 {
                continue;
            }
            let word = pool.get(id as u32);
            let Some((base @ ("bridge" | "tunnel" | "maxspeed" | "access"), _)) =
                word.split_once(':')
            else {
                continue;
            };
            let Some(code) = dictionary
                .code(word)
                .filter(|&code| usize::from(code) < KEY_LIMIT)
            else {
                continue;
            };
            let bit = masks[&dictionary.codes[base]];
            dictionary
                .schema
                .push((code, bit.trailing_zeros() as u16 + 1));
            masks.insert(code, bit);
        }
        dictionary.schema.sort_unstable();
        dictionary.finalize_tables(&masks);
        dictionary
    }

    fn finalize_tables(&mut self, masks: &FxHashMap<u16, u32>) {
        self.code_category = vec![0u32; self.words.len()];
        for (&code, &mask) in masks {
            self.code_category[usize::from(code)] = mask;
        }
        self.code_area_key = self.words.iter().map(|w| classify_area_key(w)).collect();
        self.code_area_val = self.words.iter().map(|w| classify_area_val(w)).collect();
        self.name_code = self.key_code("name");
    }

    #[inline]
    pub(super) fn key_code(&self, word: &str) -> Option<u16> {
        self.code(word)
            .filter(|&c| c != 0 && usize::from(c) < KEY_LIMIT)
    }

    #[inline]
    pub(super) fn category_bit_by_code(&self, code: u16) -> u32 {
        self.code_category
            .get(usize::from(code))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn area_key_rule_by_code(&self, code: u16) -> u8 {
        self.code_area_key
            .get(usize::from(code))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn area_val_flags_by_code(&self, code: u16) -> u16 {
        self.code_area_val
            .get(usize::from(code))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn name_code(&self) -> Option<u16> {
        self.name_code
    }

    // Filter the default catalog after enforcing both code limits. This keeps
    // numeric tag types and their area rules identical even at dictionary
    // capacity, including decimal spellings also used as rare keys.
    fn compact(&mut self, required: usize, optional_uses: &[u64]) {
        let optional = self.words.split_off(required);
        self.codes.retain(|_, code| usize::from(*code) < required);
        for (word, &uses) in optional.into_iter().zip(optional_uses) {
            if number(&word).is_some() || uses >= 300 {
                self.add(word);
            }
        }
    }

    fn add(&mut self, word: String) -> u16 {
        if let Some(code) = self.codes.get(&word) {
            return *code;
        }
        let code = self.words.len() as u16;
        self.codes.insert(word.clone(), code);
        self.words.push(word);
        code
    }

    pub(super) fn code(&self, word: &str) -> Option<u16> {
        self.codes.get(word).copied()
    }

    pub(super) fn str_meta(&self, word: &str) -> StrMeta {
        let dict_code = self.code(word).unwrap_or(u16::MAX);
        let key_code = if dict_code != 0 && usize::from(dict_code) < KEY_LIMIT {
            dict_code
        } else {
            u16::MAX
        };
        let category_bit = if dict_code != u16::MAX {
            self.category_bit_by_code(dict_code)
        } else {
            0
        };
        let (number_kind, number_val) = match number(word) {
            Some(Value::Narrow(n)) => (1, u32::from(n)),
            Some(Value::Wide(w)) => (2, w),
            _ => (0, 0),
        };
        StrMeta {
            category_bit,
            number_val,
            dict_code,
            key_code,
            area_val_flags: classify_area_val(word),
            number_kind,
            area_key_rule: classify_area_key(word),
        }
    }

    pub(super) fn build_meta(&self, pool: &StringPool) -> Vec<StrMeta> {
        (0..pool.len())
            .map(|id| self.str_meta(pool.get(id as u32)))
            .collect()
    }
}

#[inline]
pub(super) fn is_countable_word(word: &str) -> bool {
    // A narrow integer is already as compact as a dictionary code.
    !word.is_empty() && !matches!(number(word), Some(Value::Narrow(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{Tags, stage::RawStage};
    use anyhow::Result;

    #[test]
    fn value_only_codes_never_shadow_a_local_key() -> Result<()> {
        let mut stage = RawStage::new();
        let mut tags = Tags {
            keys: (0..KEY_LIMIT).map(|i| format!("key{i}")).collect(),
            values: vec!["common value".into(); KEY_LIMIT],
        };
        // This spelling is eligible as a key, with far fewer than 300 uses.
        // Keeping it preserves the text type for values with the same spelling.
        tags.keys[0] = "4.7".into();
        tags.values[3] = "4.7".into();
        tags.values[0] = "trunk".into();
        tags.values[1] = "123".into();
        for id in 1..=4 {
            if id <= 3 {
                tags.values[2] = "rare key".into();
            } else {
                tags.values[2] = "common value".into();
            }
            stage.add_node(id, 0.0, 0.0, &tags)?;
        }
        stage.add_node(
            5,
            0.0,
            0.0,
            &Tags {
                keys: vec!["trunk".into(), "rare key".into()],
                values: vec!["123".into(), "123".into()],
            },
        )?;
        let dictionary = stage.build_dictionary(BuildOptions::default());
        assert!(usize::from(dictionary.code("common value").unwrap()) >= KEY_LIMIT);
        assert!(usize::from(dictionary.code("trunk").unwrap()) < KEY_LIMIT);
        assert_eq!(dictionary.code("rare key"), None);
        assert_eq!(dictionary.code("123"), None);
        assert!(dictionary.code("4.7").is_some());
        let compact = stage.build_dictionary(BuildOptions {
            compact_dictionary: true,
            ..Default::default()
        });
        assert!(compact.words.len() < dictionary.words.len());
        assert!(compact.key_code("4.7").is_some());
        assert!(compact.code("common value").is_some());
        for word in ["trunk", "rare key", "123"] {
            assert_eq!(compact.code(word), None);
        }
        Ok(())
    }

    #[test]
    fn bounded_dict_counter_preserves_frequent_values_with_many_keys() {
        let mut counter = BoundedDictCounter::new();
        // Insert a frequent value-only string first.
        counter.observe_counts("residential", 0, 50_000);
        // Exceed DICT_COUNTER_PRUNE_THRESHOLD with distinct keys + singleton values.
        for i in 0..140_000usize {
            counter.observe_counts(&format!("custom:key:{i}"), 1, 0);
        }
        for i in 0..10_000usize {
            counter.observe_counts(&format!("rare_val_{i}"), 0, 1);
        }
        let dict = counter.build_dictionary(BuildOptions::default());
        assert!(
            dict.code("residential").is_some(),
            "frequent non-key value must survive pruning even with >128K distinct keys"
        );
    }
}
