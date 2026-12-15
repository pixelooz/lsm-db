pub mod bloom;

use std::{fs::File, io::Write, mem::DropGuard, os::unix::fs::FileExt, path::Path, sync::Arc};

use anyhow::Context;
pub use bloom::Bloom;

use crate::{
    block::Block,
    error::{Result, yeet},
};

/// Concurrent block cache shared across SSTables, keyed by `(sst_id, block_idx)`.
pub(crate) type BlockCache = moka::sync::Cache<(usize, usize), Arc<Block>>;

/// Wrapper around an immutable on-disk SSTable file providing thread-safe positional reads
/// (`pread`) and crash-safe atomic file creation.
///
/// May hold `file: None` in tests for metadata-only mock SSTables used by compaction simulations.
pub struct FileObject {
    /// Read-only handle to the backing file, or `None` for metadata-only test stubs.
    file: Option<File>,
    /// Total size of the file in bytes, used to validate read bounds without extra `stat` calls.
    size: u64,
}

impl FileObject {
    /// Reads `len` bytes starting at `offset` using positional `pread` (`read_exact_at`) so
    /// concurrent readers never mutate or contend on a shared file cursor.
    ///
    /// Returns `InvalidInput` if this is a metadata-only stub (`file` is `None`), or
    /// `Corruption` if `offset + len` overflows or exceeds `self.size`.
    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let file = match &self.file {
            Some(file) => file,
            None => yeet!(InvalidInput, "file handle is none"),
        };
        match offset.checked_add(len) {
            Some(size) if size <= self.size => {}
            _ => yeet!(Corruption, "reads beyond file bounds"),
        }
        let len = usize::try_from(len).context("u64 didn't fit")?;
        let mut buf = vec![0u8; len];
        file.read_exact_at(&mut buf, offset)?;
        Ok(buf)
    }

    /// Returns the file size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Creates a metadata-only [`FileObject`] without a backing file handle for compaction tests.
    #[cfg(test)]
    pub fn empty_meta_only(size: u64) -> Self {
        Self { file: None, size }
    }

    /// Atomically writes `data` to `path` and reopens it as a read-only [`FileObject`].
    ///
    /// Writes and `sync_all`s a `<path>.tmp` staging file (cleaned up by a `DropGuard` on any
    /// failure before rename), atomically renames it to `path`, and `sync_all`s the parent
    /// directory so the new directory entry is crash-durable.
    pub fn create_write(path: &Path, data: &[u8]) -> Result<Self> {
        let tmp_path = path.with_added_extension("tmp");
        let mut tmp_file = File::create(&tmp_path)?;
        let tmp_guard = DropGuard::new(tmp_path, |p| {
            std::fs::remove_file(p).ok();
        });
        tmp_file.write_all(data)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        std::fs::rename(&*tmp_guard, path)?;
        DropGuard::dismiss(tmp_guard);
        if let Some(parent) = path.parent() {
            let dir_path = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            File::open(dir_path)?.sync_all()?;
        }
        let file = Some(File::open(path)?);
        let size = u64::try_from(data.len()).context("usize didn't fit")?;
        Ok(Self { file, size })
    }

    /// Opens an existing SSTable file at `path` in read-only mode and records its byte length.
    pub fn open(path: &Path) -> Result<Self> {
        let file = Some(File::open(path)?);
        let size = file.as_ref().unwrap().metadata()?.len();
        Ok(Self { file, size })
    }
}
