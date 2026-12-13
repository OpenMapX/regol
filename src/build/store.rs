//! Streaming GOL 2.0 store writer with parallel in-memory tile encoding.
use super::{
    BuildOptions,
    dictionary::Dictionary,
    directory::{Directory, Placement},
    encode::{MAX_KEY_INDEXES, put, string, tile_into},
    spill::{MemoryBudget, advise_dontneed, start_writeback},
    stage::BuiltDataset,
    worker_count,
};
use anyhow::{Result, anyhow, ensure};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Seek, SeekFrom, Write},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{SystemTime, UNIX_EPOCH},
};

const PAGE: u64 = 4096;
const SEGMENT: u64 = 1 << 30;

// A GeoDesk mapped reader accesses a whole blob in one 1-GiB segment.
fn placement(next: u64, len: u64) -> Result<u64> {
    ensure!(len <= SEGMENT, "blob exceeds GOL segment size");
    let start = next.next_multiple_of(PAGE);
    Ok(if start % SEGMENT + len > SEGMENT {
        start.next_multiple_of(SEGMENT)
    } else {
        start
    })
}

#[cfg(test)]
pub(super) fn write(
    file: &mut File,
    dataset: &BuiltDataset,
    placement_data: &Placement,
    dir: Directory,
    source: &super::pbf::Header,
    dictionary: &Dictionary,
) -> Result<u32> {
    let budget = MemoryBudget::unlimited();
    write_parallel(
        file,
        dataset,
        placement_data,
        dir,
        source,
        dictionary,
        BuildOptions::default(),
        &budget,
    )
}

/// Streaming GOL 2.0 store writer used by the tile super-bucket pipeline.
/// Writes metadata up front, accepts encoded tiles in `tile_idx` order (updating
/// `dir.words[tip]`), and seals the directory + header CRC32C on `finish()`.
pub(super) struct StoreStreamWriter<'a> {
    file: &'a mut File,
    header: Vec<u8>,
    dir: Directory,
    next: u64,
    prev_advised: u64,
    last_advised: u64,
}

impl<'a> StoreStreamWriter<'a> {
    pub(super) fn begin(
        file: &'a mut File,
        dir: Directory,
        source: &super::pbf::Header,
        dictionary: &Dictionary,
        options: BuildOptions,
    ) -> Result<Self> {
        let revision = u32::try_from(source.sequence)
            .map_err(|_| anyhow!("PBF replication sequence does not fit the GOL revision field"))?;
        let mut header = vec![0u8; PAGE as usize];
        put(&mut header, 0, 0x1ce5_0d6e);
        put(&mut header, 4, 2);
        getrandom::fill(&mut header[8..16]).map_err(|e| anyhow!("generate store ID: {e}"))?;
        getrandom::fill(&mut header[64..80]).map_err(|e| anyhow!("generate tileset ID: {e}"))?;
        put(&mut header, 80, 1);
        put(&mut header, 88, PAGE as u32);
        let mut meta = (dictionary.schema.len() as u32).to_le_bytes().to_vec();
        for &(code, category) in &dictionary.schema {
            meta.extend((u32::from(category) << 16 | u32::from(code)).to_le_bytes());
        }
        put(&mut header, 84, u32::try_from(PAGE + meta.len() as u64)?);
        meta.extend((dictionary.words.len() as u16).to_le_bytes());
        for s in &dictionary.words {
            string(&mut meta, s);
        }
        put(&mut header, 92, u32::try_from(PAGE + meta.len() as u64)?);
        meta.extend(2u16.to_le_bytes());
        for s in [
            "copyright",
            "(C) OpenStreetMap contributors",
            "license",
            "Open Database License 1.0",
        ] {
            string(&mut meta, s);
        }
        ensure!(
            PAGE + meta.len() as u64 <= SEGMENT,
            "GOL metadata exceeds segment limit"
        );
        put(&mut header, 20, u32::try_from(meta.len())?);
        put(&mut header, 96, dir.zooms);
        put(&mut header, 100, options.rtree_branch_fanout as u32);
        header[103] = MAX_KEY_INDEXES;
        put(&mut header, 104, 1);
        put(&mut header, 112, crc32c::crc32c(&meta));
        put(&mut header, 108, dir.words[0] / 4);
        let catalog_crc = dir
            .words
            .iter()
            .fold(0, |crc, w| crc32c::crc32c_append(crc, &w.to_le_bytes()));
        put(&mut header, 116, catalog_crc);
        let timestamp = match source.timestamp {
            Some(seconds) => seconds
                .checked_mul(1000)
                .ok_or_else(|| anyhow!("PBF timestamp out of range"))?,
            None => u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis())?,
        };
        put(&mut header, 128, revision);
        header[136..144].copy_from_slice(&timestamp.to_le_bytes());
        file.seek(SeekFrom::Start(PAGE))?;
        file.write_all(&meta)?;
        let next = PAGE + meta.len() as u64;
        Ok(Self {
            file,
            header,
            dir,
            next,
            prev_advised: 0,
            last_advised: 0,
        })
    }

    pub(super) fn tip(&self, tile_idx: usize) -> u32 {
        self.dir.tips[tile_idx]
    }

    pub(super) fn write_tile(&mut self, tile_idx: usize, bytes: &[u8]) -> Result<()> {
        let tip = self.dir.tips[tile_idx];
        let start = placement(self.next, bytes.len() as u64)?;
        let page = start / PAGE;
        ensure!(page < 1 << 30, "GOL tile page exceeds format limit");
        self.dir.words[tip as usize] = (page as u32) << 2 | 2;
        self.file.seek(SeekFrom::Start(start))?;
        self.file.write_all(bytes)?;
        self.next = start + bytes.len() as u64;
        if self.next.saturating_sub(self.last_advised) >= 64 * 1024 * 1024 {
            start_writeback(self.file, self.last_advised, self.next - self.last_advised);
            if self.last_advised > self.prev_advised {
                advise_dontneed(
                    self.file,
                    self.prev_advised,
                    self.last_advised - self.prev_advised,
                );
            }
            self.prev_advised = self.last_advised;
            self.last_advised = self.next;
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<u32> {
        let count = u32::try_from(self.dir.tips.len())?;
        let len = self.dir.words.len() as u64 * 4;
        let start = placement(self.next, len)?;
        put(&mut self.header, 152, u32::try_from(start / PAGE)?);
        put(&mut self.header, 156, count);
        let pages = (start + len).div_ceil(PAGE);
        put(&mut self.header, 24, u32::try_from(pages)?);
        self.file.seek(SeekFrom::Start(start))?;
        {
            let mut out = std::io::BufWriter::new(&mut *self.file);
            for word in self.dir.words {
                out.write_all(&word.to_le_bytes())?;
            }
            out.flush()?;
        }
        self.file.set_len(pages * PAGE)?;
        let checksum = crc32c::crc32c(&self.header[..504]);
        put(&mut self.header, 504, checksum);
        self.file.rewind()?;
        self.file.write_all(&self.header)?;
        Ok(count)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_parallel(
    file: &mut File,
    dataset: &BuiltDataset,
    placement_data: &Placement,
    dir: Directory,
    source: &super::pbf::Header,
    dictionary: &Dictionary,
    options: BuildOptions,
    budget: &MemoryBudget,
) -> Result<u32> {
    let tips = dir.tips.clone();
    let mut writer = StoreStreamWriter::begin(file, dir, source, dictionary, options)?;
    let workers = budget.max_workers(worker_count().min(tips.len()).min(32));
    if workers > 1 && tips.len() > 1 {
        let wave = budget.tile_wave_limit(options.target_tile_bytes, workers * 2);
        let next_pos = AtomicUsize::new(0);
        let cancelled = AtomicBool::new(false);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(workers * 2);
        let recycle_rx = std::sync::Mutex::new(recycle_rx);
        std::thread::scope(|scope| -> Result<()> {
            // `(tx, rx)` lives inside `scope` and `rx` is explicitly dropped
            // before exiting so blocked worker `tx.send()` calls unblock on error.
            let (tx, rx) = mpsc::sync_channel::<(usize, Result<Vec<u8>>)>(wave);
            for _ in 0..workers {
                let tx = tx.clone();
                let tips = &tips;
                let next_pos = &next_pos;
                let cancelled = &cancelled;
                let recycle_rx = &recycle_rx;
                scope.spawn(move || {
                    loop {
                        if cancelled.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_pos.fetch_add(1, Ordering::Relaxed);
                        if idx >= tips.len() {
                            break;
                        }
                        let buf = recycle_rx
                            .lock()
                            .ok()
                            .and_then(|r| r.try_recv().ok())
                            .unwrap_or_default();
                        let encoded = tile_into(
                            dataset,
                            placement_data,
                            idx,
                            tips[idx],
                            options.rtree_branch_fanout,
                            options.rtree_leaf_size,
                            buf,
                        );
                        let failed = encoded.is_err();
                        if tx.send((idx, encoded)).is_err() || failed {
                            cancelled.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let consume_res: Result<()> = (|| {
                let mut reorder: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
                let mut write_idx = 0usize;
                let max_recycle_cap = (options.target_tile_bytes as usize)
                    .saturating_mul(4)
                    .max(4 * 1024 * 1024);
                while let Ok((idx, encoded)) = rx.recv() {
                    let bytes = encoded?;
                    reorder.insert(idx, bytes);
                    while let Some(bytes) = reorder.remove(&write_idx) {
                        writer.write_tile(write_idx, &bytes)?;
                        write_idx += 1;
                        if bytes.capacity() <= max_recycle_cap {
                            let _ = recycle_tx.try_send(bytes);
                        }
                    }
                }
                ensure!(write_idx == tips.len(), "missing encoded GOL tile");
                Ok(())
            })();
            cancelled.store(true, Ordering::Relaxed);
            drop(rx);
            consume_res
        })?;
    } else {
        let mut buf = Vec::new();
        for (idx, &tip) in tips.iter().enumerate() {
            buf = tile_into(
                dataset,
                placement_data,
                idx,
                tip,
                options.rtree_branch_fanout,
                options.rtree_leaf_size,
                buf,
            )?;
            writer.write_tile(idx, &buf)?;
        }
    }
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Library,
        build::{BuildOptions, Tags, TileZooms, pbf::Header, stage},
    };

    #[test]
    fn snapshot_revision_uses_one_word() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut raw = stage::RawStage::new();
        raw.add_node(1, 0.0, 0.0, &Tags::default())?;
        let dictionary = raw.build_dictionary(BuildOptions::default());
        let (dataset, _) = stage::resolve(raw, &dictionary)?;
        let (directory, placement_data) =
            Directory::with_target(&dataset, u64::MAX, TileZooms::Consecutive)?;
        let path = temp.path().join("revision.gol");
        let mut file = File::create(&path)?;
        let mut source = Header {
            sequence: u64::from(u32::MAX) + 1,
            ..Header::default()
        };
        let overflow = write(
            &mut file,
            &dataset,
            &placement_data,
            Directory {
                words: directory.words.clone(),
                tips: directory.tips.clone(),
                zooms: directory.zooms,
            },
            &source,
            &dictionary,
        )
        .unwrap_err();
        assert!(
            overflow
                .to_string()
                .contains("replication sequence does not fit")
        );
        assert_eq!(file.metadata()?.len(), 0);

        source.sequence = u64::from(u32::MAX);
        write(
            &mut file,
            &dataset,
            &placement_data,
            directory,
            &source,
            &dictionary,
        )?;
        let bytes = std::fs::read(path)?;
        assert_eq!(&bytes[128..132], &u32::MAX.to_le_bytes());
        assert_eq!(&bytes[132..136], &[0; 4]);
        assert_eq!(Library::new(bytes)?.revision()?, source.sequence);
        Ok(())
    }
}
