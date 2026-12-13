//! Compile an OSM PBF snapshot into a new GOL 2.0 library.
mod compact_nodes;
mod dictionary;
mod directory;
mod encode;
mod external;
mod pbf;
mod spill;
mod stage;
mod store;
mod strings;
mod tags;

use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufReader, Seek, SeekFrom},
    path::Path,
};
use tempfile::NamedTempFile;

/// Objects written and geometry or references omitted during compilation.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct BuildReport {
    /// Features written to the output.
    pub features: u64,
    /// Populated tiles written to the store.
    pub tiles: u32,
    /// Ways with missing vertices or too few vertices for their geometry.
    pub omitted_ways: u64,
    /// Relations omitted because their bounds could not be resolved.
    pub omitted_relations: u64,
    /// Member references omitted because their target was unavailable.
    pub omitted_members: u64,
}

/// Storage options for native GOL output.
#[derive(Debug, Clone, Copy)]
pub struct BuildOptions {
    /// Keep infrequent optional text in tiles to reduce global dictionary startup.
    /// Numeric representations and required index keys stay the same.
    pub compact_dictionary: bool,
    /// Approximate uncompressed feature-byte budget per tile before splitting.
    pub target_tile_bytes: u64,
    /// Maximum number of leaf tiles into which a boundary-crossing feature may
    /// be duplicated using GOL north/west suppression flags. `1` stores every
    /// feature once in its deepest enclosing tile.
    pub max_duplicate_tiles: usize,
    /// Maximum children per internal R-tree branch node (2..=255, default 8).
    pub rtree_branch_fanout: usize,
    /// Maximum feature records per R-tree leaf array.
    pub rtree_leaf_size: usize,
    /// Optional memory budget in bytes before transparently spilling staging
    /// and resolved buffers to temporary files beside the output GOL.
    /// `None` detects available system/cgroup memory automatically on Linux.
    pub memory_limit_bytes: Option<u64>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            compact_dictionary: false,
            target_tile_bytes: directory::TARGET_TILE_BYTES,
            max_duplicate_tiles: 1,
            rtree_branch_fanout: encode::RTREE_BRANCH_FANOUT,
            rtree_leaf_size: encode::RTREE_LEAF_SIZE,
            memory_limit_bytes: None,
        }
    }
}

/// Which zoom levels the writer can populate in the GOL tile directory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TileZooms {
    /// Split into four children at the next zoom level.
    #[default]
    Consecutive,
    /// Split into up to sixteen children two zoom levels down.
    Even,
}

/// Build a new file. Scratch files are created beside the destination and removed
/// on return. An existing destination is never replaced.
pub fn build_pbf(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<BuildReport> {
    build_pbf_with_options(input, output, BuildOptions::default())
}

/// Build a new GOL with an explicit dictionary policy.
pub fn build_pbf_with_options(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: BuildOptions,
) -> Result<BuildReport> {
    build_pbf_with_layout(input, output, options, TileZooms::default())
}

/// Build a GOL 2.0 snapshot with the given dictionary policy and tile hierarchy.
pub fn build_pbf_with_layout(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: BuildOptions,
    zooms: TileZooms,
) -> Result<BuildReport> {
    ensure!(
        options.target_tile_bytes > 0,
        "target_tile_bytes must be positive"
    );
    ensure!(
        options.max_duplicate_tiles >= 1,
        "max_duplicate_tiles must be at least 1"
    );
    ensure!(
        (2..=255).contains(&options.rtree_branch_fanout),
        "rtree_branch_fanout must be in 2..=255"
    );
    ensure!(
        (1..=1024).contains(&options.rtree_leaf_size),
        "rtree_leaf_size must be in 1..=1024"
    );
    let output = output.as_ref();
    ensure!(
        !output.try_exists()?,
        "output already exists: {}",
        output.display()
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut input =
        File::open(input.as_ref()).with_context(|| format!("open {}", input.as_ref().display()))?;
    let pbf_bytes = input.metadata().map(|m| m.len()).unwrap_or(0);
    let budget = spill::MemoryBudget::new(parent, options.memory_limit_bytes, pbf_bytes);
    let mut file = NamedTempFile::new_in(parent)?;
    let report = if budget.started_spilling() {
        external::build_external(input, file.as_file_mut(), options, zooms, &budget)?
    } else {
        match pbf::read(BufReader::with_capacity(256 * 1024, &mut input), &budget) {
            Ok((header, raw)) => {
                let dictionary = raw.build_dictionary(options);
                let (dataset, mut report) =
                    stage::resolve(raw, &dictionary).context("resolve OSM references")?;
                let (directory, placement) = directory::Directory::build(
                    &dataset,
                    options.target_tile_bytes,
                    options.max_duplicate_tiles,
                    zooms,
                    &budget,
                )?;
                report.tiles = store::write_parallel(
                    file.as_file_mut(),
                    &dataset,
                    &placement,
                    directory,
                    &header,
                    &dictionary,
                    options,
                    &budget,
                )?;
                report
            }
            Err(err) if err.chain().any(|e| e.is::<spill::BudgetExceeded>()) => {
                input.seek(SeekFrom::Start(0))?;
                external::build_external(input, file.as_file_mut(), options, zooms, &budget)?
            }
            Err(err) => return Err(err).context("read OSM PBF"),
        }
    };
    drop(budget);
    file.as_file().sync_all()?;
    file.persist_noclobber(output)
        .with_context(|| format!("publish {}", output.display()))?;
    Ok(report)
}

#[cfg(test)]
#[derive(Default, Clone)]
pub(super) struct Tags {
    pub keys: Vec<String>,
    pub values: Vec<String>,
}

#[inline]
pub(super) fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
}

#[inline]
fn varint(buf: &mut Vec<u8>, mut value: u64) {
    if value < 128 {
        buf.push(value as u8);
        return;
    }
    let mut tmp = [0u8; 10];
    let mut len = 0usize;
    while value >= 128 {
        tmp[len] = (value as u8) | 128;
        value >>= 7;
        len += 1;
    }
    tmp[len] = value as u8;
    buf.extend_from_slice(&tmp[..len + 1]);
}

#[inline]
fn signed(buf: &mut Vec<u8>, value: i64) {
    varint(buf, ((value << 1) ^ (value >> 63)) as u64);
}

// Low two bits distinguish the independent OSM ID namespaces.
#[inline]
fn object_id(kind: i64, id: i64) -> Result<i64> {
    ensure!((1..1_i64 << 52).contains(&id), "invalid OSM object ID {id}");
    Ok(id * 4 + kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bounds, FeatureType, Library};
    use std::collections::BTreeSet;

    #[test]
    fn only_complete_ways_mark_nodes_as_used() -> Result<()> {
        let mut raw = stage::RawStage::new();
        for id in 1..=4 {
            raw.add_node(id, id as f64, 0.0, &Tags::default())?;
        }
        raw.add_way(10, &Tags::default(), vec![1, 2])?;
        raw.add_way(11, &Tags::default(), vec![2, 1])?;
        raw.add_way(12, &Tags::default(), vec![3, 4, 99])?;
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, report) = stage::resolve(raw, &dictionary)?;
        assert_eq!(report.omitted_ways, 1);
        let mut orphans = Vec::new();
        for fi in 0..dataset.way_base {
            let f = dataset.feature(fi);
            let tags: Vec<(String, String)> = dataset
                .feature_tags(&f)
                .iter()
                .map(|&(k, v)| {
                    (
                        dataset.strings.get(k).to_owned(),
                        dataset.strings.get(v).to_owned(),
                    )
                })
                .collect();
            assert_eq!(tags, [("geodesk:orphan".to_owned(), "yes".to_owned())]);
            orphans.push(f.obj_id / 4);
        }
        assert_eq!(orphans, [3, 4]);
        Ok(())
    }

    #[test]
    fn grouped_indexes_preserve_mixed_key_and_value_queries() -> Result<()> {
        use crate::{Query, decode::Decode};
        let temp = tempfile::tempdir()?;
        let mut raw = stage::RawStage::new();
        let keys = ["amenity", "building", "highway", "shop", "route", "leisure"];
        for id in 1..=1030 {
            let mut tags = Tags {
                keys: vec!["marker".into()],
                values: vec!["bench".into()],
            };
            for (bit, key) in keys.iter().enumerate() {
                if id & (1 << bit) != 0 {
                    tags.keys.push((*key).to_owned());
                    tags.values.push("yes".into());
                }
            }
            if id <= 3 {
                tags.keys.push("bridge:structure".into());
                tags.values.push("arch".into());
            } else if id <= 6 {
                tags.keys.push("tunnel".into());
                tags.values.push("yes".into());
            }
            if id == 1 {
                tags.keys.push("bench".into());
                tags.values.push("wood".into());
            } else if id == 2 {
                tags.keys.push("sample".into());
                tags.values.push("marker".into());
            }
            raw.add_node(id, id as f64 / 10000.0, 0.0, &tags)?;
        }
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, _) = stage::resolve(raw, &dictionary)?;
        let (directory, placement) =
            directory::Directory::with_target(&dataset, u64::MAX, TileZooms::Consecutive)?;
        let path = temp.path().join("indexed.gol");
        store::write(
            &mut File::create(&path)?,
            &dataset,
            &placement,
            directory,
            &Default::default(),
            &dictionary,
        )?;
        let lib = Library::open(path)?;
        let tile = lib.tile_page(1)?;
        assert_eq!(
            lib.source().u32(tile + 24)?,
            0,
            "local features need no exports"
        );
        let roots = lib.source().relative(tile + 8, !0)?;
        let mut root = roots;
        while lib.source().u32(root)? & 1 == 0 {
            root += 8;
        }
        let root_count = (root - roots) / 8 + 1;
        assert!(root_count <= u64::from(encode::MAX_KEY_INDEXES));
        for (selector, count) in [
            ("n[bench]", 1),
            ("n[bench=wood]", 1),
            ("n[!bench]", 1029),
            ("n[marker]", 1030),
            ("n[marker=bench]", 1030),
            ("n[sample]", 1),
            ("n[sample=marker]", 1),
            ("n[bridge:structure=arch]", 3),
            ("n[tunnel]", 3),
            ("n[bridge]", 0),
            ("n[amenity][building]", 257),
        ] {
            let query = Query::parse(selector)?;
            let found = query
                .prepare(&lib)?
                .iter()
                .collect::<crate::Result<Vec<_>>>()?;
            assert_eq!(found.len(), count, "{selector}");
        }
        for f in lib.features() {
            let f = f?;
            let (key, expected) = match f.id().id {
                1 => ("bench", "wood"),
                2 => ("sample", "marker"),
                _ => continue,
            };
            assert_eq!(f.tag(key)?.unwrap().to_string(), expected);
            let tags = f.tags()?.collect::<crate::Result<Vec<_>>>()?;
            assert!(
                tags.iter()
                    .any(|t| t.key == key && t.value.to_string() == expected)
            );
        }
        Ok(())
    }

    #[test]
    fn leaves_share_tables_and_preserve_local_key_value_spellings() -> Result<()> {
        use crate::decode::Decode;
        let dir = tempfile::tempdir()?;
        let mut raw = stage::RawStage::new();
        // Far apart in spatial order, these two nodes share their entire table.
        // A second pair uses the same local spelling as a key and a value.
        for (id, key, value) in [
            (1, "first", "shared value"),
            (2, "local spelling", "odd"),
            (3, "first", "shared value"),
            (4, "other", "local spelling"),
        ] {
            raw.add_node(
                id,
                id as f64,
                0.0,
                &Tags {
                    keys: vec![key.into()],
                    values: vec![value.into()],
                },
            )?;
        }
        for id in 5..200 {
            raw.add_node(
                id,
                2.0,
                0.0,
                &Tags {
                    keys: vec!["note".into()],
                    values: vec![format!("value {id}")],
                },
            )?;
        }
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, _) = stage::resolve(raw, &dictionary)?;
        let (directory, placement) =
            directory::Directory::with_target(&dataset, u64::MAX, TileZooms::Consecutive)?;
        let path = dir.path().join("leaves.gol");
        store::write(
            &mut File::create(&path)?,
            &dataset,
            &placement,
            directory,
            &Default::default(),
            &dictionary,
        )?;
        let lib = Library::open(path)?;
        let mut shared = Vec::new();
        for feature in lib.features() {
            let f = feature?;
            match f.id().id {
                1 | 3 => {
                    assert_eq!(f.tag("first")?.unwrap().to_string(), "shared value");
                    shared.push(lib.source().relative(f.anchor() + 8, !1)?);
                }
                2 => assert_eq!(f.tag("local spelling")?.unwrap().to_string(), "odd"),
                4 => assert_eq!(f.tag("other")?.unwrap().to_string(), "local spelling"),
                id => assert_eq!(f.tag("note")?.unwrap().to_string(), format!("value {id}")),
            }
        }
        assert_eq!(shared.len(), 2);
        assert_eq!(shared[0], shared[1]);
        Ok(())
    }

    #[test]
    fn even_zooms_address_all_sixteen_children_in_row_order() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut raw = stage::RawStage::new();
        let mut id = 0;
        for lat in [80.0, 40.0, -40.0, -80.0] {
            for lon in [-140.0, -50.0, 50.0, 140.0] {
                id += 1;
                raw.add_node(id, lon, lat, &Tags::default())?;
            }
        }
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, _) = stage::resolve(raw, &dictionary)?;
        let (directory, placement) =
            directory::Directory::with_target(&dataset, 1, TileZooms::Even)?;
        assert_eq!(directory.words[2], 0xffff);
        let path = temp.path().join("grid.gol");
        store::write(
            &mut File::create(&path)?,
            &dataset,
            &placement,
            directory,
            &Default::default(),
            &dictionary,
        )?;
        let lib = Library::open(path)?;
        let mut found = 0;
        for f in lib.features() {
            let f = f?;
            let ids = lib
                .in_bounds(f.bounds()?)
                .map(|item| item.map(|f| f.id()))
                .collect::<crate::Result<Vec<_>>>()?;
            assert_eq!(ids, [f.id()]);
            found += 1;
        }
        assert_eq!(found, 16);
        Ok(())
    }

    #[test]
    fn border_duplication_preserves_integrity_and_exact_query_identities() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("stress.osm.pbf");
        std::fs::write(&src, include_bytes!("../../tests/fixtures/stress.osm.pbf"))?;
        let single_path = dir.path().join("single.gol");
        let dup_path = dir.path().join("dup.gol");
        build_pbf_with_layout(
            &src,
            &single_path,
            BuildOptions {
                target_tile_bytes: 16 * 1024,
                max_duplicate_tiles: 1,
                ..Default::default()
            },
            TileZooms::Consecutive,
        )?;
        build_pbf_with_layout(
            &src,
            &dup_path,
            BuildOptions {
                target_tile_bytes: 16 * 1024,
                max_duplicate_tiles: 16,
                ..Default::default()
            },
            TileZooms::Consecutive,
        )?;
        let single = Library::open(&single_path)?;
        let dup = Library::open(&dup_path)?;
        dup.check_integrity()?;
        let ids = |lib: &Library<_>, bounds: Option<Bounds>| -> crate::Result<Vec<_>> {
            let mut v = match bounds {
                None => lib
                    .features()
                    .map(|f| f.map(|f| f.id()))
                    .collect::<crate::Result<Vec<_>>>()?,
                Some(b) => lib
                    .in_bounds(b)
                    .map(|f| f.map(|f| f.id()))
                    .collect::<crate::Result<Vec<_>>>()?,
            };
            let len = v.len();
            v.sort();
            v.dedup();
            assert_eq!(
                v.len(),
                len,
                "duplicate feature returned for bounds={bounds:?}"
            );
            Ok(v)
        };
        assert_eq!(ids(&single, None)?, ids(&dup, None)?);
        let world_bounds = single
            .features()
            .map(|f| f.and_then(|f| f.bounds()))
            .collect::<crate::Result<Vec<_>>>()?;
        for sample in world_bounds.into_iter().step_by(37) {
            assert_eq!(ids(&single, Some(sample))?, ids(&dup, Some(sample))?);
        }
        Ok(())
    }

    #[test]
    fn crossing_tiles_preserves_member_order_ids_and_parent_links() -> Result<()> {
        for zooms in [TileZooms::Consecutive, TileZooms::Even] {
            check_cross_tile_links(zooms)?;
        }
        Ok(())
    }

    fn check_cross_tile_links(zooms: TileZooms) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (header, raw) = pbf::read(
            include_bytes!("../../tests/fixtures/basic.osm.pbf").as_slice(),
            &spill::MemoryBudget::unlimited(),
        )?;
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, _) = stage::resolve(raw, &dictionary)?;
        let (directory, placement) = directory::Directory::with_target(&dataset, 1, zooms)?;
        let path = dir.path().join("tiled.gol");
        let count = store::write(
            &mut File::create(&path)?,
            &dataset,
            &placement,
            directory,
            &header,
            &dictionary,
        )?;
        assert!(count > 2);
        let lib = Library::open(path)?;
        let mut seen = BTreeSet::new();
        for feature in lib.features() {
            let f = feature?;
            assert!(seen.insert(f.id()));
            if f.kind() == FeatureType::Way && f.id().id == 10 {
                let nodes = f
                    .feature_nodes()?
                    .map(|n| n.map(|f| f.id().id))
                    .collect::<crate::Result<Vec<_>>>()?;
                assert_eq!(nodes, [5, 1]);
            }
            if f.kind() == FeatureType::Relation && f.id().id == 21 {
                let members = f
                    .members()?
                    .map(|m| m.map(|m| (m.feature.id().id, m.role.into_owned())))
                    .collect::<crate::Result<Vec<_>>>()?;
                assert_eq!(
                    members,
                    [
                        (5, "stop".into()),
                        (10, "".into()),
                        (1, "custom rôle".into()),
                        (5, "stop".into())
                    ]
                );
            }
            if f.kind() == FeatureType::Node && f.id().id == 1 {
                let parents = f
                    .parent_relations()?
                    .map(|p| p.map(|p| p.id().id))
                    .collect::<crate::Result<Vec<_>>>()?;
                assert_eq!(parents, [21, 22]);
            }
        }
        assert_eq!(seen.len(), 8);
        let crossing = lib
            .in_bounds(Bounds::new(-1, -1, 1, 1)?)
            .map(|f| f.map(|f| f.id().to_string()))
            .collect::<crate::Result<BTreeSet<_>>>()?;
        assert_eq!(crossing, ["R21", "R22", "W10"].map(str::to_owned).into());
        Ok(())
    }

    type FeatureDump = (
        String,
        bool,
        Bounds,
        Vec<(String, String)>,
        Vec<u64>,
        Vec<(String, String)>,
        Vec<u64>,
    );

    fn dump_library<S: crate::source::Source>(lib: &Library<S>) -> crate::Result<Vec<FeatureDump>> {
        let mut rows = Vec::new();
        for feat in lib.features() {
            let f = feat?;
            let mut tags: Vec<(String, String)> = f
                .tags()?
                .map(|t| {
                    let t = t?;
                    Ok((t.key.into_owned(), t.value.to_string()))
                })
                .collect::<crate::Result<_>>()?;
            tags.sort();
            let fnodes = if f.kind() == FeatureType::Way {
                f.feature_nodes()?
                    .map(|n| n.map(|n| n.id().id))
                    .collect::<crate::Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            let members = if f.kind() == FeatureType::Relation {
                f.members()?
                    .map(|m| m.map(|m| (m.feature.id().to_string(), m.role.into_owned())))
                    .collect::<crate::Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            let parents = f
                .parent_relations()?
                .map(|p| p.map(|p| p.id().id))
                .collect::<crate::Result<Vec<_>>>()?;
            rows.push((
                f.id().to_string(),
                f.is_area(),
                f.bounds()?,
                tags,
                fnodes,
                members,
                parents,
            ));
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(rows)
    }

    #[test]
    fn spilled_build_matches_in_memory_across_fixtures_and_duplication() -> Result<()> {
        let _lock = EXTERNAL_TEST_FLAGS_LOCK.lock().unwrap();
        let dir = tempfile::tempdir()?;
        let fixtures: &[(&str, &[u8], u64, usize)] = &[
            (
                "basic",
                include_bytes!("../../tests/fixtures/basic.osm.pbf"),
                1,
                1,
            ),
            (
                "wide",
                include_bytes!("../../tests/fixtures/wide_exports.osm.pbf"),
                16 * 1024,
                16,
            ),
        ];

        for &(name, pbf_bytes, target_tile_bytes, max_duplicate_tiles) in fixtures {
            let src = dir.path().join(format!("{name}.osm.pbf"));
            std::fs::write(&src, pbf_bytes)?;

            let mem_path = dir.path().join(format!("{name}-mem.gol"));
            let spill_path = dir.path().join(format!("{name}-spill.gol"));

            build_pbf_with_layout(
                &src,
                &mem_path,
                BuildOptions {
                    target_tile_bytes,
                    max_duplicate_tiles,
                    memory_limit_bytes: None,
                    ..Default::default()
                },
                TileZooms::Consecutive,
            )?;
            build_pbf_with_layout(
                &src,
                &spill_path,
                BuildOptions {
                    target_tile_bytes,
                    max_duplicate_tiles,
                    memory_limit_bytes: Some(0),
                    ..Default::default()
                },
                TileZooms::Consecutive,
            )?;

            // Ensure no leftover .regol-spill-* temporary directories remain.
            let leftover: Vec<_> = std::fs::read_dir(dir.path())?
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().starts_with(".regol-spill-"))
                .collect();
            assert!(
                leftover.is_empty(),
                "leftover spill directories after {name} build: {leftover:?}"
            );

            let mem_lib = Library::open(&mem_path)?;
            let spill_lib = Library::open(&spill_path)?;
            spill_lib.check_integrity()?;

            assert_eq!(
                dump_library(&mem_lib)?,
                dump_library(&spill_lib)?,
                "spilled build output diverged from in-memory build for {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn spilled_build_external_merges_unsorted_nodes_and_rejects_duplicates() -> Result<()> {
        let dir = tempfile::tempdir()?;

        // Feed 100,000 reversed-ID nodes (1.6 MiB > 1 MiB minimum sort buffer)
        // across two chunks so CompactNodeBuilder executes multi-run external k-way merge sort.
        let build_unsorted = |include_dup: bool| -> Result<compact_nodes::CompactNodeStore> {
            let budget = spill::MemoryBudget::force_spill_in(dir.path(), 0);
            let mut builder = compact_nodes::CompactNodeBuilder::new();
            let mut chunk0 = Vec::with_capacity(50_000);
            for i in (50_001..=100_000i64).rev() {
                chunk0.push(stage::RawNode {
                    id: i,
                    x: (i as i32) * 10,
                    y: (i as i32) * 5,
                });
            }
            builder.push_seq(0, false, chunk0, &budget)?;

            let mut chunk1 = Vec::with_capacity(50_001);
            for i in (1..=50_000i64).rev() {
                chunk1.push(stage::RawNode {
                    id: i,
                    x: (i as i32) * 10,
                    y: (i as i32) * 5,
                });
            }
            if include_dup {
                chunk1.push(stage::RawNode {
                    id: 75_000,
                    x: 1,
                    y: 2,
                });
            }
            builder.push_seq(1, false, chunk1, &budget)?;
            builder.finish(&budget)
        };

        let store = build_unsorted(false)?;
        assert_eq!(store.len, 100_000);
        let mut count = 0u64;
        store.for_each_xy_in_chunk_range(0, store.num_chunks(), |nidx, x, y| {
            let expected_id = (nidx + 1) as i32;
            assert_eq!((x, y), (expected_id * 10, expected_id * 5));
            count += 1;
            Ok(())
        })?;
        assert_eq!(count, 100_000);

        let err = match build_unsorted(true) {
            Ok(_) => panic!("expected duplicate node ID to fail in external merge"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("duplicate OSM node ID 75000"),
            "unexpected error: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn fast_mercator_projection_is_bit_exact() -> Result<()> {
        use crate::coordinates::WORLD_WIDTH as WIDTH;
        let reference_y = |lat: f64| -> i32 {
            let lat = lat.clamp(-85.05112878, 85.051128776);
            (((lat + 90.0) * std::f64::consts::PI / 360.0).tan().ln() * WIDTH
                / std::f64::consts::TAU)
                .round() as i32
        };
        // Sweep 200,000 latitudes uniformly across [-90, 90] plus dense polar edge sweeps.
        for i in 0..=200_000 {
            let lat = -90.0 + (i as f64) * (180.0 / 200_000.0);
            let (_, y) = stage::project(1, 0.0, lat)?;
            assert_eq!(y, reference_y(lat), "lat={lat}");
        }
        for i in 0..=10_000 {
            let lat = 85.0 + (i as f64) * (0.06 / 10_000.0);
            let (_, y_pos) = stage::project(1, 0.0, lat)?;
            let (_, y_neg) = stage::project(1, 0.0, -lat)?;
            assert_eq!(y_pos, reference_y(lat), "lat={lat}");
            assert_eq!(y_neg, reference_y(-lat), "lat=-{lat}");
        }
        Ok(())
    }

    #[test]
    fn branchless_morton_cell_matches_reference() {
        let reference = |bbox: [i32; 4]| -> u32 {
            let col = |x: i32| x as u32 ^ (1 << 31);
            let row = |y: i32| !col(y);
            let (west, south, east, north) =
                (col(bbox[0]), row(bbox[1]), col(bbox[2]), row(bbox[3]));
            let depth = ((west ^ east) | (north ^ south)).leading_zeros().min(12);
            let mut key = 1u32;
            for bit in (32 - depth..32).rev() {
                key = (key << 2) | (((north >> bit) & 1) << 1) | ((west >> bit) & 1);
            }
            key
        };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_i32 = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_f491_4f6c_dd1d) as i32
        };
        for _ in 0..20_000 {
            let (a, b) = (next_i32(), next_i32());
            let (c, d) = (next_i32(), next_i32());
            let bbox = [a.min(b), c.min(d), a.max(b), c.max(d)];
            assert_eq!(directory::cell(bbox), reference(bbox), "bbox={bbox:?}");
        }
        for bbox in [
            [i32::MIN, i32::MIN, i32::MAX, i32::MAX],
            [0, 0, 0, 0],
            [i32::MIN, i32::MAX, i32::MIN, i32::MAX],
            [i32::MAX, i32::MIN, i32::MAX, i32::MIN],
        ] {
            assert_eq!(directory::cell(bbox), reference(bbox), "bbox={bbox:?}");
        }
    }

    #[test]
    fn compact_node_store_round_trips_sorted_unsorted_and_sparse_lookups() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let budget = spill::MemoryBudget::force_spill_in(dir.path(), 0);

        // Unsorted multi-chunk input with > 10,000 nodes (spans 3 compact chunks).
        let mut builder = compact_nodes::CompactNodeBuilder::new();
        let mut chunk0 = Vec::new();
        for i in (5_001..=10_000i64).rev() {
            chunk0.push(stage::RawNode {
                id: i * 3,
                x: (i as i32) * 100 - 500_000,
                y: -(i as i32) * 77 + 200_000,
            });
        }
        let mut chunk1 = Vec::new();
        for i in (1..=5_000i64).rev() {
            chunk1.push(stage::RawNode {
                id: i * 3,
                x: (i as i32) * 100 - 500_000,
                y: -(i as i32) * 77 + 200_000,
            });
        }
        builder.push_seq(0, false, chunk0, &budget)?;
        builder.push_seq(1, false, chunk1, &budget)?;
        let store = builder.finish(&budget)?;
        assert_eq!(store.len, 10_000);
        assert_eq!(store.num_chunks(), 3);

        // Sparse mini-block resolution across chunk 1 (indices 4096..8192).
        let mut raw_buf = Vec::new();
        let reqs = [
            (4100 * 3, 1u32),
            (6000 * 3, 2u32),
            (8191 * 3, 3u32),
            (8192 * 3, 4u32),
        ];
        let mut found = Vec::new();
        store.resolve_chunk_reqs(1, &reqs, &mut raw_buf, |p, nidx, n| {
            found.push((p, nidx, n.id, n.x, n.y));
            Ok(())
        })?;
        assert_eq!(
            found,
            vec![
                (
                    1,
                    4099,
                    4100 * 3,
                    4100 * 100 - 500_000,
                    -4100 * 77 + 200_000
                ),
                (
                    2,
                    5999,
                    6000 * 3,
                    6000 * 100 - 500_000,
                    -6000 * 77 + 200_000
                ),
                (
                    3,
                    8190,
                    8191 * 3,
                    8191 * 100 - 500_000,
                    -8191 * 77 + 200_000
                ),
                (
                    4,
                    8191,
                    8192 * 3,
                    8192 * 100 - 500_000,
                    -8192 * 77 + 200_000
                ),
            ]
        );
        Ok(())
    }

    #[test]
    fn compact_node_store_id_rank_dense_sparse_and_negative_ids() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let budget = spill::MemoryBudget::force_spill_in(dir.path(), 0);

        // Mix negative IDs, a dense 65K block (>4224 IDs), sparse blocks, and a far-away ID
        // (>4M hi-blocks away so `direct_table` falls back to binary search on `block_his`).
        let mut expected: Vec<stage::RawNode> = Vec::new();
        for id in [-10_000_000i64, -500, -1, 0, 1, 7] {
            expected.push(stage::RawNode {
                id,
                x: (id as i32).wrapping_mul(13),
                y: (id as i32).wrapping_mul(-17),
            });
        }
        // Dense block in hi = (100_000 >> 16): 5,000 IDs within one 65,536-ID window.
        let dense_base = 1i64 << 20;
        for k in 0..5_000i64 {
            let id = dense_base + k * 5;
            expected.push(stage::RawNode {
                id,
                x: 1_000_000 + (k as i32) * 31,
                y: -2_000_000 + (k as i32) * 19,
            });
        }
        // Far-away ID beyond 4,000,000 65K blocks.
        let far_id = 10_000_000_000_000i64;
        expected.push(stage::RawNode {
            id: far_id,
            x: 42,
            y: -99,
        });

        for use_id_rank in [false, true] {
            let mut builder = compact_nodes::CompactNodeBuilder::new_with_id_rank(use_id_rank);
            builder.push_seq(0, true, expected.clone(), &budget)?;
            let store = builder.finish(&budget)?;
            assert_eq!(store.len, expected.len() as u64);
            assert_eq!(store.has_id_rank(), use_id_rank);

            // Verify `lookup_nidx` + `decode_xy_chunk_from_slice` when `id_rank` is enabled.
            if use_id_rank {
                for (i, n) in expected.iter().enumerate() {
                    assert_eq!(store.lookup_nidx(n.id), Some(i as u64));
                }
                assert_eq!(store.lookup_nidx(-999_999), None);
                assert_eq!(store.lookup_nidx(dense_base + 1), None);
                assert_eq!(store.lookup_nidx(far_id + 1), None);
            }

            // Verify `for_each_xy_in_chunk_range` round-trips every coordinate.
            let mut got_xy = Vec::with_capacity(expected.len());
            store.for_each_xy_in_chunk_range(0, store.num_chunks(), |nidx, x, y| {
                got_xy.push((nidx, x, y));
                Ok(())
            })?;
            assert_eq!(got_xy.len(), expected.len());
            for (i, &(nidx, x, y)) in got_xy.iter().enumerate() {
                assert_eq!(nidx, i as u64);
                assert_eq!((x, y), (expected[i].x, expected[i].y));
            }

            // Verify `for_each_surviving_in_chunk` round-trips IDs and coordinates.
            // `build_node_rank` keeps nodes where `is_feature || !used_by_way`,
            // so mark every node as used by a way and only every 7th node as a feature.
            let surv = compact_nodes::AtomicBitSet::new(store.len);
            let used = compact_nodes::AtomicBitSet::new(store.len);
            for i in 0..expected.len() {
                used.set(i as u64);
                if i % 7 == 0 {
                    surv.set(i as u64);
                }
            }
            let rank = compact_nodes::build_node_rank(&surv, &used)?;
            let mut got_surv = Vec::new();
            store.for_each_surviving_in_chunk_range(
                0,
                store.num_chunks(),
                &rank,
                |nidx, fidx, rn| {
                    got_surv.push((nidx, fidx, rn.id, rn.x, rn.y));
                    Ok(())
                },
            )?;
            let exp_surv: Vec<_> = (0..expected.len())
                .step_by(7)
                .enumerate()
                .map(|(fidx, i)| {
                    (
                        i as u64,
                        fidx as u32,
                        expected[i].id,
                        expected[i].x,
                        expected[i].y,
                    )
                })
                .collect();
            assert_eq!(got_surv, exp_surv);
        }
        Ok(())
    }

    static EXTERNAL_TEST_FLAGS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn single_sweep_stage4_matches_in_memory_on_all_fixtures() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let fixtures: &[(&str, &[u8], u64, usize, TileZooms)] = &[
            (
                "builder",
                include_bytes!("../../tests/fixtures/builder.osm.pbf"),
                16 * 1024,
                1,
                TileZooms::Consecutive,
            ),
            (
                "stress",
                include_bytes!("../../tests/fixtures/stress.osm.pbf"),
                16 * 1024,
                16,
                TileZooms::Consecutive,
            ),
            (
                "coincident",
                include_bytes!("../../tests/fixtures/coincident.osm.pbf"),
                4 * 1024,
                4,
                TileZooms::Even,
            ),
            (
                "geometry",
                include_bytes!("../../tests/fixtures/geometry.osm.pbf"),
                8 * 1024,
                4,
                TileZooms::Consecutive,
            ),
        ];

        let _lock = EXTERNAL_TEST_FLAGS_LOCK.lock().unwrap();
        struct ResetFlag;
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                external::FORCE_SINGLE_SWEEP_STAGE4
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        external::FORCE_SINGLE_SWEEP_STAGE4.store(true, std::sync::atomic::Ordering::Relaxed);
        let _guard = ResetFlag;

        for &(name, pbf_bytes, target_tile_bytes, max_dup, zooms) in fixtures {
            let src = dir.path().join(format!("{name}.osm.pbf"));
            std::fs::write(&src, pbf_bytes)?;
            let mem_path = dir.path().join(format!("{name}-mem.gol"));
            let ss_path = dir.path().join(format!("{name}-ss.gol"));

            let mem_rep = build_pbf_with_layout(
                &src,
                &mem_path,
                BuildOptions {
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: None,
                    ..Default::default()
                },
                zooms,
            )?;

            // Use `external::build_external` with a 32 MiB budget so `NodeIdRank` is
            // enabled (`use_id_rank = true`) and `FORCE_SINGLE_SWEEP_STAGE4` runs Phases 4.1-4.3!
            let budget = spill::MemoryBudget::force_spill_in(dir.path(), 32 * 1024 * 1024);
            let mut ss_out = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&ss_path)?;
            let ss_rep = external::build_external(
                std::fs::File::open(&src)?,
                &mut ss_out,
                BuildOptions {
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: Some(32 * 1024 * 1024),
                    ..Default::default()
                },
                zooms,
                &budget,
            )?;
            assert_eq!(
                mem_rep, ss_rep,
                "Single-Sweep BuildReport mismatch on {name}"
            );

            let mem_lib = Library::open(&mem_path)?;
            let ss_lib = Library::open(&ss_path)?;
            ss_lib.check_integrity()?;
            let mut mem_ids: Vec<(FeatureType, u64, [i32; 4])> = mem_lib
                .features()
                .map(|r| {
                    let f = r?;
                    let b = f.bounds()?;
                    Ok((f.kind(), f.id().id, [b.min.x, b.min.y, b.max.x, b.max.y]))
                })
                .collect::<crate::Result<_>>()?;
            let mut ss_ids: Vec<(FeatureType, u64, [i32; 4])> = ss_lib
                .features()
                .map(|r| {
                    let f = r?;
                    let b = f.bounds()?;
                    Ok((f.kind(), f.id().id, [b.min.x, b.min.y, b.max.x, b.max.y]))
                })
                .collect::<crate::Result<_>>()?;
            mem_ids.sort();
            ss_ids.sort();
            assert_eq!(mem_ids, ss_ids, "Single-Sweep feature mismatch on {name}");
        }
        Ok(())
    }

    #[test]
    fn external_pipeline_matches_in_memory_on_all_fixtures() -> Result<()> {
        let _lock = EXTERNAL_TEST_FLAGS_LOCK.lock().unwrap();
        let dir = tempfile::tempdir()?;
        type FixtureCase = (&'static str, &'static [u8], u64, usize, TileZooms, bool);
        let fixtures: &[FixtureCase] = &[
            (
                "builder",
                include_bytes!("../../tests/fixtures/builder.osm.pbf"),
                16 * 1024,
                1,
                TileZooms::Consecutive,
                false,
            ),
            (
                "builder_compact",
                include_bytes!("../../tests/fixtures/builder.osm.pbf"),
                16 * 1024,
                1,
                TileZooms::Even,
                true,
            ),
            (
                "stress",
                include_bytes!("../../tests/fixtures/stress.osm.pbf"),
                16 * 1024,
                16,
                TileZooms::Consecutive,
                false,
            ),
            (
                "coincident",
                include_bytes!("../../tests/fixtures/coincident.osm.pbf"),
                4 * 1024,
                4,
                TileZooms::Even,
                false,
            ),
            (
                "geometry",
                include_bytes!("../../tests/fixtures/geometry.osm.pbf"),
                8 * 1024,
                4,
                TileZooms::Consecutive,
                false,
            ),
        ];

        for &(name, pbf_bytes, target_tile_bytes, max_dup, zooms, compact_dict) in fixtures {
            let src = dir.path().join(format!("{name}.osm.pbf"));
            std::fs::write(&src, pbf_bytes)?;
            let mem_path = dir.path().join(format!("{name}-mem.gol"));
            let ext_path = dir.path().join(format!("{name}-ext.gol"));

            let mem_rep = build_pbf_with_layout(
                &src,
                &mem_path,
                BuildOptions {
                    compact_dictionary: compact_dict,
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: None,
                    ..Default::default()
                },
                zooms,
            )?;
            let ext_rep = build_pbf_with_layout(
                &src,
                &ext_path,
                BuildOptions {
                    compact_dictionary: compact_dict,
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: Some(0),
                    ..Default::default()
                },
                zooms,
            )?;
            assert_eq!(mem_rep, ext_rep, "BuildReport mismatch on {name}");

            let mem_lib = Library::open(&mem_path)?;
            let ext_lib = Library::open(&ext_path)?;
            ext_lib.check_integrity()?;

            assert_eq!(
                dump_library(&mem_lib)?,
                dump_library(&ext_lib)?,
                "external pipeline diverged on {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn fused_sampled_dict_and_stage41_matches_in_memory_on_all_fixtures() -> Result<()> {
        let dir = tempfile::tempdir()?;
        type FixtureCase = (&'static str, &'static [u8], u64, usize, TileZooms, bool);
        let fixtures: &[FixtureCase] = &[
            (
                "builder",
                include_bytes!("../../tests/fixtures/builder.osm.pbf"),
                16 * 1024,
                1,
                TileZooms::Consecutive,
                false,
            ),
            (
                "builder_compact",
                include_bytes!("../../tests/fixtures/builder.osm.pbf"),
                16 * 1024,
                1,
                TileZooms::Even,
                true,
            ),
            (
                "stress",
                include_bytes!("../../tests/fixtures/stress.osm.pbf"),
                16 * 1024,
                16,
                TileZooms::Consecutive,
                false,
            ),
            (
                "coincident",
                include_bytes!("../../tests/fixtures/coincident.osm.pbf"),
                4 * 1024,
                4,
                TileZooms::Even,
                false,
            ),
            (
                "geometry",
                include_bytes!("../../tests/fixtures/geometry.osm.pbf"),
                8 * 1024,
                4,
                TileZooms::Consecutive,
                false,
            ),
        ];

        let _lock = EXTERNAL_TEST_FLAGS_LOCK.lock().unwrap();
        struct ResetFusedFlags;
        impl Drop for ResetFusedFlags {
            fn drop(&mut self) {
                external::FORCE_FUSED_PASS1_FOR_TEST
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                external::FORCE_SINGLE_SWEEP_STAGE4
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        external::FORCE_FUSED_PASS1_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        external::FORCE_SINGLE_SWEEP_STAGE4.store(true, std::sync::atomic::Ordering::Relaxed);
        let _guard = ResetFusedFlags;

        for &(name, pbf_bytes, target_tile_bytes, max_dup, zooms, compact_dict) in fixtures {
            let src = dir.path().join(format!("{name}.osm.pbf"));
            std::fs::write(&src, pbf_bytes)?;
            let mem_path = dir.path().join(format!("{name}-mem.gol"));
            let fused_path = dir.path().join(format!("{name}-fused.gol"));

            let mem_rep = build_pbf_with_layout(
                &src,
                &mem_path,
                BuildOptions {
                    compact_dictionary: compact_dict,
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: None,
                    ..Default::default()
                },
                zooms,
            )?;

            let budget = spill::MemoryBudget::force_spill_in(dir.path(), 32 * 1024 * 1024);
            let mut fused_out = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&fused_path)?;
            let fused_rep = external::build_external(
                std::fs::File::open(&src)?,
                &mut fused_out,
                BuildOptions {
                    compact_dictionary: compact_dict,
                    target_tile_bytes,
                    max_duplicate_tiles: max_dup,
                    memory_limit_bytes: Some(32 * 1024 * 1024),
                    ..Default::default()
                },
                zooms,
                &budget,
            )?;
            assert_eq!(mem_rep, fused_rep, "Fused BuildReport mismatch on {name}");

            let mem_lib = Library::open(&mem_path)?;
            let fused_lib = Library::open(&fused_path)?;
            fused_lib.check_integrity()?;

            assert_eq!(
                dump_library(&mem_lib)?,
                dump_library(&fused_lib)?,
                "fused pipeline diverged on {name}"
            );
        }
        Ok(())
    }
}
