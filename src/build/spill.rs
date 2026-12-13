//! Transparent memory-budget detection and disk-backed spill storage for the
//! GOL builder.
//!
//! When available memory is sufficient, the builder runs entirely in RAM with
//! zero disk I/O overhead. When the input exceeds the memory budget (detected
//! automatically from Linux `/proc/meminfo` and cgroups, or configured via
//! `BuildOptions::memory_limit_bytes`), large staging and resolved buffers spill
//! transparently into temporary files beside the output GOL and are removed
//! automatically on completion or error.
use super::strings::FxHashMap;
use anyhow::{Context, Result, ensure};
use std::{
    fs::{File, OpenOptions},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    },
};
use tempfile::TempDir;

pub(super) const PAGE_SHIFT: usize = 16;
pub(super) const PAGE_SIZE: usize = 1 << PAGE_SHIFT; // 64 KiB
const WRITER_BUF_BYTES: usize = 256 * 1024;

/// Sentinel error returned by `pbf::read` when in-memory staging exceeds
/// `MemoryBudget` mid-stream, signalling `build_pbf_with_layout` to rewind and
/// fall back to the bounded-memory external pipeline.
#[derive(Debug)]
pub(super) struct BudgetExceeded;

impl std::fmt::Display for BudgetExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("in-memory staging exceeded memory budget")
    }
}

impl std::error::Error for BudgetExceeded {}

/// Detect available memory in bytes (Linux `/proc/meminfo` + cgroup v2/v1).
/// Returns `None` on platforms where automatic detection is unavailable.
fn detect_available_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut best: Option<u64> = None;
        let mut consider = |bytes: u64| {
            best = Some(best.map_or(bytes, |cur| cur.min(bytes)));
        };

        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        consider(kib.saturating_mul(1024));
                    }
                    break;
                }
            }
        }

        // cgroup v2 memory limit (memory.max / memory.high minus memory.current).
        let read_u64 = |path: &str| -> Option<u64> {
            std::fs::read_to_string(path)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        };
        let cg2_current = read_u64("/sys/fs/cgroup/memory.current").unwrap_or(0);
        for path in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.high"] {
            if let Some(limit) = read_u64(path) {
                consider(limit.saturating_sub(cg2_current));
            }
        }

        // cgroup v1 fallback.
        if let Some(limit) = read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            && limit < (1u64 << 60)
        {
            let usage = read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes").unwrap_or(0);
            consider(limit.saturating_sub(usage));
        }

        best
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Coordinates transparent spilling and owns both a RAM-first compressed spill
/// pool (up to 50% of the memory budget) and the lazy temporary spill directory.
pub(super) struct MemoryBudget {
    parent: PathBuf,
    limit_bytes: Option<u64>,
    started_spilling: bool,
    spilling: AtomicBool,
    live_bytes: AtomicU64,
    ram_spill_cap: u64,
    ram_spill_used: AtomicU64,
    ram_blobs: Mutex<FxHashMap<String, Arc<Vec<u8>>>>,
    temp_dir: Mutex<Option<TempDir>>,
}

impl MemoryBudget {
    pub(super) fn new(parent: &Path, explicit_limit: Option<u64>, pbf_bytes: u64) -> Self {
        let limit_bytes = match explicit_limit {
            Some(limit) => Some(limit),
            None => detect_available_memory().map(|avail| (avail / 5).saturating_mul(3)),
        };
        // Compressed OSM PBFs expand ~6-8x in peak in-memory staging RAM.
        // Start spilling upfront when the estimated peak exceeds the budget.
        let initial_spill =
            limit_bytes.is_some_and(|budget| budget == 0 || pbf_bytes.saturating_mul(8) > budget);
        let ram_spill_cap = match limit_bytes {
            Some(0) => 0,
            Some(b) => b / 2,
            None => 2 * 1024 * 1024 * 1024,
        };
        Self {
            parent: parent.to_path_buf(),
            limit_bytes,
            started_spilling: initial_spill,
            spilling: AtomicBool::new(initial_spill),
            live_bytes: AtomicU64::new(0),
            ram_spill_cap,
            ram_spill_used: AtomicU64::new(0),
            ram_blobs: Mutex::new(FxHashMap::default()),
            temp_dir: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(super) fn unlimited() -> Self {
        Self {
            parent: std::env::temp_dir(),
            limit_bytes: None,
            started_spilling: false,
            spilling: AtomicBool::new(false),
            live_bytes: AtomicU64::new(0),
            ram_spill_cap: 2 * 1024 * 1024 * 1024,
            ram_spill_used: AtomicU64::new(0),
            ram_blobs: Mutex::new(FxHashMap::default()),
            temp_dir: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(super) fn force_spill_in(parent: &Path, budget_bytes: u64) -> Self {
        Self {
            parent: parent.to_path_buf(),
            limit_bytes: Some(budget_bytes),
            started_spilling: true,
            spilling: AtomicBool::new(true),
            live_bytes: AtomicU64::new(0),
            ram_spill_cap: budget_bytes / 2,
            ram_spill_used: AtomicU64::new(0),
            ram_blobs: Mutex::new(FxHashMap::default()),
            temp_dir: Mutex::new(None),
        }
    }

    #[inline]
    pub(super) fn started_spilling(&self) -> bool {
        self.started_spilling
    }

    #[inline]
    pub(super) fn is_spilling(&self) -> bool {
        self.spilling.load(Ordering::Relaxed)
    }

    /// Account for newly retained in-memory staging bytes; returns `true` once
    /// spilling is active (either previously or triggered by this allocation).
    #[inline]
    pub(super) fn account(&self, added_bytes: u64) -> bool {
        if self.spilling.load(Ordering::Relaxed) {
            return true;
        }
        let Some(budget) = self.limit_bytes else {
            return false;
        };
        let total = self
            .live_bytes
            .fetch_add(added_bytes, Ordering::Relaxed)
            .saturating_add(added_bytes);
        if total > budget / 2 {
            self.spilling.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Create a fresh read/write temporary spill file inside the lazy temp dir.
    pub(super) fn create_file(&self, name: &str) -> Result<File> {
        let mut guard = self.temp_dir.lock().unwrap();
        if guard.is_none() {
            let mut builder = tempfile::Builder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                builder.permissions(std::fs::Permissions::from_mode(0o700));
            }
            let dir = builder
                .prefix(".regol-spill-")
                .tempdir_in(&self.parent)
                .with_context(|| format!("create spill directory in {}", self.parent.display()))?;
            *guard = Some(dir);
        }
        let path = guard.as_ref().unwrap().path().join(name);
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("create spill file {}", path.display()))
    }

    /// Open an existing named spill file read-only with an independent file offset
    /// (safe for concurrent seeking/reading across worker threads).
    pub(super) fn open_read(&self, name: &str) -> Result<File> {
        let guard = self.temp_dir.lock().unwrap();
        let dir = guard
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("spill directory not initialized"))?;
        let path = dir.path().join(name);
        File::open(&path).with_context(|| format!("open spill file {}", path.display()))
    }

    /// Remove a named spill entry early (either from the RAM spill pool or disk),
    /// immediately reclaiming RAM or disk space.
    pub(super) fn remove_file(&self, name: &str) {
        if let Some(arc) = self.ram_blobs.lock().unwrap().remove(name) {
            self.release_ram(arc.len() as u64);
            return;
        }
        let guard = self.temp_dir.lock().unwrap();
        if let Some(dir) = guard.as_ref() {
            let _ = std::fs::remove_file(dir.path().join(name));
        }
    }

    /// Try to atomically reserve `bytes` from the RAM-first spill pool.
    #[inline]
    pub(super) fn try_reserve_ram(&self, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        if self.ram_spill_cap == 0 {
            return false;
        }
        let mut cur = self.ram_spill_used.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_add(bytes);
            if next > self.ram_spill_cap {
                return false;
            }
            match self.ram_spill_used.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Release `bytes` previously reserved from the RAM-first spill pool.
    #[inline]
    pub(super) fn release_ram(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.ram_spill_used.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.ram_spill_used.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Create a RAM-first spill writer that starts in memory and transparently
    /// overflows to a disk file only if the RAM spill pool fills up.
    pub(super) fn create_spill_writer(
        &self,
        name: &str,
        disk_buf_cap: usize,
    ) -> Result<SpillWriter<'_>> {
        if self.ram_spill_cap > 0 {
            Ok(SpillWriter(SpillWriterInner::Ram {
                budget: self,
                name: name.to_owned(),
                buf: Vec::new(),
                reserved: 0,
                disk_buf_cap,
            }))
        } else {
            let f = self.create_file(name)?;
            Ok(SpillWriter(SpillWriterInner::Disk {
                writer: BufWriter::with_capacity(disk_buf_cap, f),
                written: 0,
            }))
        }
    }

    /// Open a named spill entry (from RAM pool or disk) for sequential reading.
    pub(super) fn open_spill_read(&self, name: &str) -> Result<SpillReader> {
        if let Some(arc) = self.ram_blobs.lock().unwrap().get(name).cloned() {
            return Ok(SpillReader::Ram { data: arc, pos: 0 });
        }
        Ok(SpillReader::Disk(sequential_reader(self.open_read(name)?)?))
    }

    /// Take full ownership of a named spill entry's bytes (zero-copy move if in RAM,
    /// or 4-way parallel `pread` on disk!) and immediately delete/reclaim
    /// its RAM or disk storage.
    pub(super) fn take_spill_bytes(&self, name: &str) -> Result<Vec<u8>> {
        if let Some(arc) = self.ram_blobs.lock().unwrap().remove(name) {
            self.release_ram(arc.len() as u64);
            return Ok(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()));
        }
        let mut data = Vec::new();
        {
            let file = self.open_read(name)?;
            let len = usize::try_from(file.metadata()?.len())
                .map_err(|_| anyhow::anyhow!("spill file length exceeds usize"))?;
            read_file_all_fast(&file, len, &mut data)?;
        }
        self.remove_file(name);
        Ok(data)
    }

    /// Byte length of a named spill entry (in RAM pool or on disk).
    pub(super) fn spill_len(&self, name: &str) -> u64 {
        if let Some(arc) = self.ram_blobs.lock().unwrap().get(name) {
            return arc.len() as u64;
        }
        self.open_read(name)
            .and_then(|f| Ok(f.metadata()?.len()))
            .unwrap_or(0)
    }

    fn store_ram_blob(&self, name: String, data: Vec<u8>) {
        if let Some(old) = self.ram_blobs.lock().unwrap().insert(name, Arc::new(data)) {
            self.release_ram(old.len() as u64);
        }
    }

    pub(super) fn limit_bytes(&self) -> u64 {
        self.limit_bytes.unwrap_or(4 * 1024 * 1024 * 1024)
    }

    /// Target size per rolling spill shard file (`64 MiB..=1 GiB`), balancing
    /// progressive disk reclamation and multi-core scan parallelism against FD count.
    pub(super) fn part_target_bytes(&self) -> u64 {
        (self.limit_bytes() / 16).clamp(64 * 1024 * 1024, 1024 * 1024 * 1024)
    }

    pub(super) fn sort_buffer_bytes(&self) -> usize {
        let budget = self.limit_bytes.unwrap_or(256 * 1024 * 1024);
        (budget / 4).clamp(1024 * 1024, 4 * 1024 * 1024 * 1024) as usize
    }

    pub(super) fn way_batch_bytes(&self) -> usize {
        let budget = self.limit_bytes.unwrap_or(512 * 1024 * 1024);
        (budget / 3).clamp(4 * 1024 * 1024, 8 * 1024 * 1024 * 1024) as usize
    }

    /// Cap worker parallelism under tight memory budgets so per-worker scratch
    /// buffers and allocator arenas fit comfortably inside the budget.
    pub(super) fn max_workers(&self, default_workers: usize) -> usize {
        if !self.is_spilling() {
            return default_workers;
        }
        match self.limit_bytes {
            Some(budget) => {
                let allowed = (budget / (32 * 1024 * 1024)).clamp(1, 32) as usize;
                default_workers.min(allowed).max(1)
            }
            None => default_workers,
        }
    }

    /// Cap in-flight encoded tiles in `store::write_parallel`.
    pub(super) fn tile_wave_limit(&self, target_tile_bytes: u64, default_wave: usize) -> usize {
        if !self.is_spilling() {
            return default_wave;
        }
        match self.limit_bytes {
            Some(budget) => {
                let allowed = ((budget / 6) / target_tile_bytes.max(1)).clamp(2, 32) as usize;
                default_wave.min(allowed).max(2)
            }
            None => default_wave,
        }
    }
}

enum SpillWriterInner<'a> {
    Ram {
        budget: &'a MemoryBudget,
        name: String,
        buf: Vec<u8>,
        reserved: u64,
        disk_buf_cap: usize,
    },
    Disk {
        writer: BufWriter<File>,
        written: u64,
    },
    Closed,
}

/// Streaming spill writer that buffers in the RAM-first spill pool and
/// transparently overflows to a disk file if the pool fills up.
pub(super) struct SpillWriter<'a>(SpillWriterInner<'a>);

impl Drop for SpillWriter<'_> {
    fn drop(&mut self) {
        if let SpillWriterInner::Ram {
            budget, reserved, ..
        } = &mut self.0
        {
            let r = std::mem::take(reserved);
            budget.release_ram(r);
        }
    }
}

impl SpillWriter<'_> {
    fn spill_to_disk(&mut self) -> io::Result<()> {
        let (budget, name, buf, reserved, disk_buf_cap) = match &self.0 {
            SpillWriterInner::Ram {
                budget,
                name,
                buf,
                reserved,
                disk_buf_cap,
            } => (
                *budget,
                name.as_str(),
                buf.as_slice(),
                *reserved,
                *disk_buf_cap,
            ),
            SpillWriterInner::Disk { .. } | SpillWriterInner::Closed => return Ok(()),
        };
        let f = budget.create_file(name).map_err(io::Error::other)?;
        let mut bw = BufWriter::with_capacity(disk_buf_cap, f);
        if let Err(err) = bw.write_all(buf) {
            drop(bw);
            budget.remove_file(name);
            return Err(err);
        }
        let written = buf.len() as u64;
        // Infallible transition: clear RAM reservation before replacing `self.0`
        // so `Drop` never double-releases.
        if let SpillWriterInner::Ram {
            buf: ram_buf,
            reserved: ram_reserved,
            ..
        } = &mut self.0
        {
            *ram_buf = Vec::new();
            *ram_reserved = 0;
        }
        budget.release_ram(reserved);
        self.0 = SpillWriterInner::Disk {
            writer: bw,
            written,
        };
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        match std::mem::replace(&mut self.0, SpillWriterInner::Closed) {
            SpillWriterInner::Ram {
                budget,
                name,
                mut buf,
                reserved,
                ..
            } => {
                buf.shrink_to_fit();
                let len = buf.len() as u64;
                if reserved > len {
                    budget.release_ram(reserved - len);
                }
                budget.store_ram_blob(name, buf);
                Ok(())
            }
            SpillWriterInner::Disk {
                mut writer,
                written,
            } => {
                writer.flush()?;
                let f = writer.into_inner().map_err(|e| e.into_error())?;
                advise_dontneed(&f, 0, written);
                Ok(())
            }
            SpillWriterInner::Closed => Ok(()),
        }
    }
}

impl Write for SpillWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        if let SpillWriterInner::Ram {
            budget,
            buf,
            reserved,
            ..
        } = &mut self.0
        {
            let needed = (buf.len() + data.len()) as u64;
            if needed <= *reserved {
                buf.extend_from_slice(data);
                return Ok(data.len());
            }
            let exact_grow = needed - *reserved;
            let batch_grow = exact_grow.max(256 * 1024);
            if budget.try_reserve_ram(batch_grow) {
                *reserved += batch_grow;
                buf.extend_from_slice(data);
                return Ok(data.len());
            }
            if batch_grow != exact_grow && budget.try_reserve_ram(exact_grow) {
                *reserved += exact_grow;
                buf.extend_from_slice(data);
                return Ok(data.len());
            }
            self.spill_to_disk()?;
        }
        if let SpillWriterInner::Disk { writer, written } = &mut self.0 {
            writer.write_all(data)?;
            *written += data.len() as u64;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.0 {
            SpillWriterInner::Ram { .. } | SpillWriterInner::Closed => Ok(()),
            SpillWriterInner::Disk { writer, .. } => writer.flush(),
        }
    }
}

/// Sequential reader over either a RAM-pool spill entry or a disk spill file.
pub(super) enum SpillReader {
    Ram { data: Arc<Vec<u8>>, pos: usize },
    Disk(io::BufReader<File>),
}

impl Read for SpillReader {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Ram { data, pos } => {
                let avail = data.len().saturating_sub(*pos);
                let take = avail.min(buf.len());
                if take > 0 {
                    buf[..take].copy_from_slice(&data[*pos..*pos + take]);
                    *pos += take;
                }
                Ok(take)
            }
            Self::Disk(r) => r.read(buf),
        }
    }
}

/// Fast full-file reader using 4-way parallel `pread` on large files (>= 16 MiB)
/// and sequential 4 MiB `pread` chunks on smaller files.
pub(super) fn read_file_all_fast(file: &File, total: usize, dst: &mut Vec<u8>) -> io::Result<()> {
    dst.resize(total, 0);
    if total == 0 {
        return Ok(());
    }
    const STEP: usize = 4 * 1024 * 1024;
    #[cfg(any(unix, windows))]
    let parallel = total >= 16 * 1024 * 1024;
    #[cfg(not(any(unix, windows)))]
    let parallel = false;
    if !parallel {
        let mut off = 0usize;
        while off < total {
            let end = (off + STEP).min(total);
            read_exact_at(file, off as u64, &mut dst[off..end])?;
            off = end;
        }
        return Ok(());
    }
    const READ_THREADS: usize = 4;
    let chunk = total.div_ceil(READ_THREADS).next_multiple_of(PAGE_SIZE);
    let mut segs: Vec<(u64, &mut [u8])> = Vec::with_capacity(READ_THREADS);
    let mut rest = dst.as_mut_slice();
    let mut off = 0u64;
    while !rest.is_empty() {
        let take = chunk.min(rest.len());
        let (head, tail) = rest.split_at_mut(take);
        segs.push((off, head));
        off += take as u64;
        rest = tail;
    }
    let res: Vec<io::Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(segs.len());
        for (base_off, seg) in segs {
            handles.push(scope.spawn(move || {
                let mut local_off = 0usize;
                while local_off < seg.len() {
                    let end = (local_off + STEP).min(seg.len());
                    read_exact_at(file, base_off + local_off as u64, &mut seg[local_off..end])?;
                    local_off = end;
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in res {
        r?;
    }
    Ok(())
}

/// Cross-platform positioned read (100% safe Rust).
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
    while !dst.is_empty() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(dst, offset)?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(dst, offset)?
        };
        #[cfg(not(any(unix, windows)))]
        let n = {
            let mut f = file;
            f.seek(SeekFrom::Start(offset))?;
            f.read(dst)?
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in spill file",
            ));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Sequential buffered writer over a spill `File`.
pub(super) struct BlobWriter {
    writer: BufWriter<File>,
    written: u64,
}

impl BlobWriter {
    pub(super) fn new(file: File) -> Self {
        Self {
            writer: BufWriter::with_capacity(WRITER_BUF_BYTES, file),
            written: 0,
        }
    }

    pub(super) fn append(&mut self, bytes: &[u8]) -> Result<u64> {
        let start = self.written;
        self.writer.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(start)
    }

    pub(super) fn into_file(mut self) -> Result<(File, u64)> {
        self.writer.flush()?;
        let file = self
            .writer
            .into_inner()
            .map_err(|e| anyhow::anyhow!("flush spill writer: {}", e.error()))?;
        Ok((file, self.written))
    }
}

/// Compact O(1) rank index mapping `u64` indices (>4B supported) to dense `u32`
/// feature/export indices (`0..total`, or `u32::MAX` if unset) in 1.5 bits/entry.
pub(super) struct BitRank {
    words: Vec<u64>,
    prefix: Vec<u32>,
    total: u32,
}

impl BitRank {
    pub(super) fn from_words(words: Vec<u64>) -> Result<Self> {
        let mut prefix = Vec::with_capacity(words.len());
        let mut running = 0u64;
        for &word in &words {
            ensure!(
                running < u64::from(u32::MAX),
                "BitRank entry count exceeds 4 billion limit"
            );
            prefix.push(running as u32);
            running += u64::from(word.count_ones());
        }
        ensure!(
            running < u64::from(u32::MAX),
            "BitRank entry count exceeds 4 billion limit"
        );
        Ok(Self {
            words,
            prefix,
            total: running as u32,
        })
    }

    pub(super) fn from_node_flags(
        node_flags: &[AtomicU8],
        is_feature_bit: u8,
        used_by_way_bit: u8,
    ) -> Result<Self> {
        let num_words = node_flags.len().div_ceil(64);
        let mut words = vec![0u64; num_words];
        for (wi, chunk) in node_flags.chunks(64).enumerate() {
            let mut bits = 0u64;
            for (bi, f) in chunk.iter().enumerate() {
                let v = f.load(Ordering::Relaxed);
                if (v & is_feature_bit) != 0 || (v & used_by_way_bit) == 0 {
                    bits |= 1u64 << bi;
                }
            }
            words[wi] = bits;
        }
        Self::from_words(words)
    }

    /// Build a compact O(1) rank index from an arbitrary bitset (`Vec<AtomicU64>`).
    pub(super) fn from_atomic_bitset(bits: Vec<AtomicU64>) -> Result<Self> {
        let words = bits.into_iter().map(AtomicU64::into_inner).collect();
        Self::from_words(words)
    }

    #[inline]
    pub(super) fn word(&self, w: usize) -> u64 {
        self.words.get(w).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn prefix(&self, w: usize) -> u32 {
        self.prefix[w]
    }

    #[inline]
    pub(super) fn total_features(&self) -> usize {
        self.total as usize
    }

    #[inline]
    pub(super) fn get(&self, idx: u64) -> u32 {
        let w = (idx >> 6) as usize;
        let bit = (idx & 63) as u32;
        let word = self.words[w];
        if (word >> bit) & 1 == 0 {
            return u32::MAX;
        }
        let mask = (1u64 << bit) - 1;
        self.prefix[w] + (word & mask).count_ones()
    }

    /// Exclusive prefix count of set bits in `0..idx` in O(1).
    #[inline]
    pub(super) fn rank(&self, idx: usize) -> usize {
        let w = idx >> 6;
        if w >= self.words.len() {
            return self.total as usize;
        }
        let bit = idx & 63;
        let mask = (1u64 << bit) - 1;
        (self.prefix[w] + (self.words[w] & mask).count_ones()) as usize
    }
}

/// Read exact bytes from a raw spill `File` at `offset`.
pub(super) fn read_file_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> Result<()> {
    read_exact_at(file, offset, dst).context("read raw spill file")
}

/// Non-blocking hint to start asynchronous kernel writeback of `[offset..offset+len)`
/// so dirty pages drain smoothly to storage without throttling the writer thread.
#[inline]
pub(super) fn start_writeback(file: &File, offset: u64, len: u64) {
    #[cfg(all(target_os = "linux", feature = "mmap"))]
    {
        use std::os::unix::io::AsRawFd;
        #[allow(unsafe_code)]
        {
            // SAFETY: `sync_file_range` with `SYNC_FILE_RANGE_WRITE` is a pure
            // non-blocking advisory writeback initiation on a valid live fd.
            let _ = unsafe {
                libc::sync_file_range(
                    file.as_raw_fd(),
                    offset as libc::off64_t,
                    len as libc::off64_t,
                    libc::SYNC_FILE_RANGE_WRITE,
                )
            };
        }
    }
    #[cfg(not(all(target_os = "linux", feature = "mmap")))]
    {
        let _ = (file, offset, len);
    }
}

/// Hint to the OS kernel that the byte range `[offset..offset+len)` of `file`
/// is no longer needed in the page cache, preventing streaming reads/writes from
/// evicting hot working sets or pushing anonymous pages to swap.
#[inline]
pub(super) fn advise_dontneed(file: &File, offset: u64, len: u64) {
    #[cfg(all(target_os = "linux", feature = "mmap"))]
    {
        use std::os::unix::io::AsRawFd;
        #[allow(unsafe_code)]
        {
            // SAFETY: `posix_fadvise` is a pure advisory syscall on a valid live fd.
            let _ = unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    offset as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
        }
    }
    #[cfg(not(all(target_os = "linux", feature = "mmap")))]
    {
        let _ = (file, offset, len);
    }
}

/// Cached check for `REGOL_BUILD_PROGRESS` environment variable.
#[inline]
pub(super) fn show_progress() -> bool {
    static SHOW: OnceLock<bool> = OnceLock::new();
    *SHOW.get_or_init(|| std::env::var_os("REGOL_BUILD_PROGRESS").is_some())
}

/// Helper for streaming a `File` sequentially from offset 0.
pub(super) fn sequential_reader(mut file: File) -> Result<std::io::BufReader<File>> {
    file.seek(SeekFrom::Start(0))?;
    Ok(std::io::BufReader::with_capacity(WRITER_BUF_BYTES, file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn spill_directory_is_private() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let parent = tempfile::tempdir()?;
        let budget = MemoryBudget::force_spill_in(parent.path(), 0);
        budget.create_file("private.spill")?;
        let dir = budget.temp_dir.lock().unwrap();
        let mode = dir
            .as_ref()
            .unwrap()
            .path()
            .metadata()?
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0);
        Ok(())
    }

    #[test]
    fn bit_rank_maps_exact_feature_indices() -> Result<()> {
        let flags: Vec<AtomicU8> = (0..300)
            .map(|i| {
                // Features are indices divisible by 3 or 5.
                let v = if i % 3 == 0 || i % 5 == 0 { 16 } else { 8 };
                AtomicU8::new(v)
            })
            .collect();
        let rank = BitRank::from_node_flags(&flags, 16, 8)?;
        let mut expected_idx = 0u32;
        for i in 0..300u64 {
            if i % 3 == 0 || i % 5 == 0 {
                assert_eq!(rank.get(i), expected_idx, "i={i}");
                expected_idx += 1;
            } else {
                assert_eq!(rank.get(i), u32::MAX, "i={i}");
            }
        }
        assert_eq!(rank.total_features(), expected_idx as usize);
        Ok(())
    }
}
