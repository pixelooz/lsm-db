pub mod bloom;

use std::{fs::File, io::Write, mem::DropGuard, os::unix::fs::FileExt, path::Path, sync::Arc};

use anyhow::Context;
pub use bloom::Bloom;
use bytes::{Buf, BufMut, Bytes};

use crate::{
    block::Block,
    error::{Result, require, yeet},
    key::KeyBytes,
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

/// Index entry describing a single data block inside an SSTable.
///
/// Stored in sorted order in the SSTable metadata section so lookups can binary-search
/// `first_key` / `last_key` bounds before issuing disk reads for the block itself.
///
/// # Wire Format (big-endian)
///
/// A slice of `BlockMeta` values encodes as:
///
/// ```text
/// +---------------+------------------------------------------------+--------------+
/// | entries (u32) | BlockMeta 0 | BlockMeta 1 | ... | BlockMeta N  | crc32 (u32)  |
/// +---------------+------------------------------------------------+--------------+
/// |<---------------------- covered by crc32 ---------------------->|
/// ```
///
/// Each `BlockMeta` entry encodes as:
///
/// ```text
/// +--------------+--------------------+-------------------+--------------------+
/// | offset (u64) | first_key_len (u16)| first_key (bytes) | first_key_ts (u64) |
/// +--------------+--------------------+-------------------+--------------------+
/// | last_key_len (u16) | last_key (bytes) | last_key_ts (u64)                  |
/// +--------------------+------------------+------------------------------------+
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMeta {
    /// First (smallest) timestamped key stored in this data block.
    pub first_key: KeyBytes,
    /// Starting byte offset of this data block from the beginning of the SSTable file.
    pub offset: u64,
    /// Last (largest) timestamped key stored in this data block.
    pub last_key: KeyBytes,
}

impl BlockMeta {
    /// Creates a [`BlockMeta`] describing a block starting at file offset `offset` covering
    /// keys in `[first_key, last_key]`.
    pub fn new(first_key: KeyBytes, offset: u64, last_key: KeyBytes) -> Self {
        Self {
            first_key,
            offset,
            last_key,
        }
    }

    /// Serializes `block_metas` into `buffer` using the big-endian layout documented on [`BlockMeta`],
    /// appending a trailing `crc32` checksum over the encoded `entries` count and all meta entries.
    ///
    /// Returns `InvalidInput` if `block_metas` is empty, or an error if the entry count or any key
    /// length overflows its `u32` / `u16` prefix.
    pub fn encode(block_metas: &[BlockMeta], buffer: &mut Vec<u8>) -> Result<()> {
        require!(
            !block_metas.is_empty(),
            InvalidInput,
            "metas cannot be empty"
        );
        let original_index = buffer.len();

        let mut additional = 0;
        additional += 4; // entries
        for meta in block_metas {
            additional += size_of::<u64>(); // offset
            additional += size_of::<u16>(); // first key len
            additional += meta.first_key.len(); // first key bytes
            additional += size_of::<u64>(); // first key ts
            additional += size_of::<u16>(); // last key len
            additional += meta.last_key.len(); // last key bytes
            additional += size_of::<u64>(); // last key ts
        }
        additional += 4; // crc
        buffer.reserve(additional);

        let entry_count =
            u32::try_from(block_metas.len()).context("block meta lenght exceeds bounds")?;
        buffer.put_u32(entry_count);
        for meta in block_metas {
            buffer.put_u64(meta.offset);

            let first_key = &meta.first_key;
            let key_len = u16::try_from(first_key.len()).context("invalid key len")?;
            buffer.put_u16(key_len);
            buffer.put(first_key.bytes_ref());
            buffer.put_u64(first_key.ts());

            let last_key = &meta.last_key;
            let key_len = u16::try_from(last_key.len()).context("invalid key len")?;
            buffer.put_u16(key_len);
            buffer.put(last_key.bytes_ref());
            buffer.put_u64(last_key.ts());
        }
        buffer.put_u32(crc32fast::hash(&buffer[original_index..]));
        Ok(())
    }

    /// Decodes a `Vec<BlockMeta>` from the big-endian wire layout documented on [`BlockMeta`].
    ///
    /// Expects `buffer` to hold:
    ///
    /// ```text
    /// [ entries (u32) | BlockMeta 0..entries | crc32 (u32) ]
    /// ```
    ///
    /// Validates the trailing `crc32` (computed over `buffer[..len - 4]`), minimum entry size,
    /// non-empty key ordering (`first_key <= last_key`, `prev.last_key < curr.first_key`), and
    /// that all metadata bytes are consumed. Returns `Corruption` on checksum mismatch or
    /// malformed framing.
    pub fn decode(buffer: &[u8]) -> Result<Vec<BlockMeta>> {
        require!(buffer.len() >= 8, Corruption, "invalid buffer length");
        let read_crc = (&buffer[buffer.len() - 4..]).get_u32();
        let curr_crc = crc32fast::hash(&buffer[..buffer.len() - 4]);
        require!(read_crc == curr_crc, Corruption, "crc hash mismatch");
        let num_entries =
            usize::try_from((&buffer[..4]).get_u32()).context("u32 doesn't fit usize")?;
        require!(num_entries >= 1, Corruption, "must have atleast one entry");
        let mut metadata = &buffer[4..buffer.len() - 4];
        let rem = metadata.len() / 30;
        require!(num_entries <= rem, Corruption, "invalid entry count");
        let mut block_metas: Vec<BlockMeta> = Vec::with_capacity(num_entries);
        for i in 0..num_entries {
            require!(metadata.remaining() >= 10, Corruption, "not enough bytes");
            let offset = metadata.get_u64();
            if i == 0 {
                require!(offset == 0, Corruption, "first offset is not 0");
            }
            let first_key_len = usize::from(metadata.get_u16());
            require!(first_key_len >= 1, Corruption, "key should not be emtpy");
            require!(
                metadata.remaining() >= first_key_len + 8 + 2,
                Corruption,
                "out of bounds"
            );
            let key_data = &metadata[..first_key_len];
            metadata.advance(first_key_len);
            let first_key_ts = metadata.get_u64();
            let bytes = Bytes::copy_from_slice(key_data);
            let first_key = KeyBytes::new(bytes, first_key_ts);
            let last_key_len = usize::from(metadata.get_u16());
            require!(last_key_len >= 1, Corruption, "key should not be emtpy");
            require!(
                metadata.remaining() >= last_key_len + 8,
                Corruption,
                "out of bounds"
            );
            let key_data = &metadata[..last_key_len];
            metadata.advance(last_key_len);
            let last_key_ts = metadata.get_u64();
            let bytes = Bytes::copy_from_slice(key_data);
            let last_key = KeyBytes::new(bytes, last_key_ts);
            require!(first_key <= last_key, Corruption, "keys in wrong order");
            let curr = BlockMeta::new(first_key, offset, last_key);
            if let Some(prev) = block_metas.last() {
                require!(
                    prev.last_key < curr.first_key,
                    Corruption,
                    "keys not strictly increasing"
                );
                require!(
                    prev.offset < curr.offset,
                    Corruption,
                    "offset not strictly increasing"
                );
            }
            block_metas.push(curr);
        }
        require!(metadata.is_empty(), Corruption, "metadata should be empty");
        Ok(block_metas)
    }
}
