pub mod bloom;
pub mod builder;
pub mod iterator;

pub use bloom::Bloom;
pub use builder::SsTableBuilder;
pub use iterator::SsTableIterator;

use std::{fs::File, io::Write, mem::DropGuard, os::unix::fs::FileExt, path::Path, sync::Arc};

use anyhow::Context;
use bytes::{Buf, BufMut, Bytes};

use crate::{
    block::Block,
    error::{Result, StorageError, require, yeet},
    key::{Key, KeyBytes, KeySlice},
};

/// Magic bytes (`"LSST"` in ASCII) stored in the SSTable footer to identify valid table files.
pub const MAGIC_NUMBER: u32 = 0x4C53_5354;

/// Fixed byte length of the trailing SSTable footer
/// (`meta_offset` + `bloom_offset` + `max_ts` + `version` + `magic` + `crc32`).
pub const SST_FOOTER_SIZE: u8 = 36;

/// On-disk SSTable format version expected when opening files.
pub const VERSION_NUMBER: u32 = 1;

/// Concurrent block cache shared across SSTables, keyed by `(sst_id, block_idx)`.
pub type BlockCache = moka::sync::Cache<(usize, usize), Arc<Block>>;

/// Wrapper around an immutable on-disk SSTable file providing thread-safe positional reads
/// (`pread`) and crash-safe atomic file creation.
///
/// May hold `file: None` in tests for metadata-only mock SSTables used by compaction simulations.
#[derive(Debug)]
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
        // TODO: move dir syncing to a function of its own `sync_dir()`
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
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file: Some(file),
            size: len,
        })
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
        if !metadata.is_empty() {
            yeet!(Corruption, "metadata not empty; has trailing bytes");
        }
        Ok(block_metas)
    }
}

/// Immutable sorted string table (SSTable) on disk.
///
/// An SSTable holds sorted, non-overlapping `(key, ts, value)` entries split into fixed-budget
/// data [`Block`]s, indexed in memory by [`BlockMeta`] and guarded against unnecessary disk reads
/// by an optional [`Bloom`] filter.
///
/// # On-Disk Wire Layout (big-endian)
///
/// ```text
/// +--------------------------------------------------------------------------------+
/// | Data Section (0 .. meta_offset)                                                |
/// |   [ Block 0 | crc32 (u32) ] [ Block 1 | crc32 (u32) ] ... [ Block N | crc32 ]  |
/// +--------------------------------------------------------------------------------+
/// | Meta Section (meta_offset .. bloom_offset)                                     |
/// |   [ entries (u32) | BlockMeta 0..entries | crc32 (u32) ]                       |
/// +--------------------------------------------------------------------------------+
/// | Bloom Section (bloom_offset .. footer_offset)                                  |
/// |   [ filter bitset (nbytes) | k (u8) | crc32 (u32) ]                            |
/// +--------------------------------------------------------------------------------+
/// | Footer (last SST_FOOTER_SIZE = 36 bytes: file_size - 36 .. file_size)          |
/// |   [ meta_offset (u64) | bloom_offset (u64) | max_ts (u64) |                    |
/// |     version (u32)     | magic (u32)        | crc32 (u32)  ]                    |
/// +--------------------------------------------------------------------------------+
///     |<------------------- 32 bytes covered by footer crc32 ------------------->|
/// ```
///
/// Footer field sizes: `8 + 8 + 8 + 4 + 4 + 4 = 36` bytes (`SST_FOOTER_SIZE`).
#[derive(Debug)]
pub struct SsTable {
    /// Sorted per-block index (`offset`, `first_key`, `last_key`) kept in memory for block binary search.
    block_metas: Vec<BlockMeta>,
    /// Underlying read-only file handle (or metadata-only stub in tests) for positional `pread`s.
    file_object: FileObject,
    /// Byte offset where the `BlockMeta` section starts (also the exclusive end of the last data block).
    meta_offset: u64,
    /// Optional bloom filter over user keys in this SSTable (`None` if disabled or metadata-only).
    bloom: Option<Bloom>,
    /// Smallest timestamped key stored in this SSTable (`block_metas[0].first_key`).
    first_key: KeyBytes,
    /// Unique SSTable identifier (used for file naming `<id>.sst` and block cache keys).
    sst_id: usize,
    /// Largest timestamped key stored in this SSTable (`block_metas.last().last_key`).
    last_key: KeyBytes,
    /// Optional shared cache storing decoded blocks under `(sst_id, block_idx)`.
    block_cache: Option<Arc<BlockCache>>,
    /// Maximum MVCC timestamp present across all entries in this SSTable.
    max_ts: u64,
}

impl SsTable {
    /// Opens an existing SSTable from `object`, validating the 36-byte footer, metadata section,
    /// and bloom filter according to the invariants documented on [`SsTable`].
    ///
    /// Returns `Corruption` if the file is truncated, any checksum/magic/version mismatches, or
    /// section offsets violate bounds.
    pub fn open(sst_id: usize, cache: Option<Arc<BlockCache>>, object: FileObject) -> Result<Self> {
        let footer_size = u64::from(SST_FOOTER_SIZE);
        require!(
            object.size >= footer_size,
            Corruption,
            "file smaller than expected"
        );
        let footer_offset = object.size - footer_size;
        let footer = object.read(footer_offset, footer_size)?;
        let disk_crc = (&footer[footer.len() - 4..]).get_u32();
        let mut footer = &footer[..footer.len() - 4];
        let curr_crc = crc32fast::hash(footer);
        require!(disk_crc == curr_crc, Corruption, "crc mismatch");

        let meta_offset = footer.get_u64();
        let bloom_offset = footer.get_u64();
        let max_ts = footer.get_u64();
        let version = footer.get_u32();
        let magic = footer.get_u32();
        require!(
            version == VERSION_NUMBER,
            Corruption,
            "version number mismatch"
        );
        require!(magic == MAGIC_NUMBER, Corruption, "magic number mismatch");
        require!(
            0 < meta_offset,
            Corruption,
            "meta offset `{meta_offset}` must be greater than 0"
        );
        require!(
            meta_offset < bloom_offset,
            Corruption,
            "meta offset and bloom offset are out of order",
        );
        require!(
            bloom_offset <= footer_offset,
            Corruption,
            "bloom offset and footer offset are out of order"
        );
        let meta_section = object.read(meta_offset, bloom_offset - meta_offset)?;
        let block_metas = BlockMeta::decode(&meta_section)?;

        let last_block = block_metas.last().expect("must have one block");
        match meta_offset.checked_sub(last_block.offset) {
            Some(diff) if diff > 4 => {}
            _ => yeet!(Corruption, "invalid last block offset or missing crc"),
        }
        let first_block = block_metas.first().expect("must have one block");
        require!(
            first_block.offset == 0,
            Corruption,
            "first block offset does not point to 0"
        );
        let bloom = if footer_offset != bloom_offset {
            let bloom_section = object.read(bloom_offset, footer_offset - bloom_offset)?;
            let bloom = Bloom::decode(&bloom_section)?;
            Some(bloom)
        } else {
            None
        };
        Ok(Self {
            first_key: first_block.first_key.clone(),
            last_key: last_block.last_key.clone(),
            file_object: object,
            meta_offset,
            bloom,
            sst_id,
            block_metas,
            block_cache: cache,
            max_ts,
        })
    }

    /// Creates a metadata-only [`SsTable`] without a backing file handle (`file: None`) for
    /// compaction simulator and planner tests.
    ///
    /// Note the parameter order: `last_key` precedes `first_key`.
    #[cfg(test)]
    pub fn create_meta_only(
        sst_id: usize,
        size: u64,
        last_key: KeyBytes,
        first_key: KeyBytes,
    ) -> Self {
        Self {
            block_metas: Vec::new(),
            file_object: FileObject { file: None, size },
            meta_offset: 0,
            bloom: None,
            first_key,
            sst_id,
            last_key,
            block_cache: None,
            max_ts: 0,
        }
    }

    /// Returns `true` if `key` at `read_ts` might exist in this SSTable, or `false` if it is
    /// definitely absent (letting callers skip disk reads).
    ///
    /// Checks table key bounds first, then probes the optional [`Bloom`] filter by user key:
    /// - Lower bound checks user key only (`key < first_key.bytes_ref()`), because an entry
    ///   sharing `first_key`'s user key with `ts <= read_ts` can still appear later in the table.
    /// - Upper bound compares `Key::new(key, read_ts) > last_key`: because entries sort by
    ///   `(user_key ASC, ts DESC)`, `last_key` holds the smallest `ts` for its user key, so any
    ///   visible version with `ts <= read_ts` cannot sort after `last_key`.
    pub fn may_contain(&self, key: &[u8], read_ts: u64) -> bool {
        if key < self.first_key.bytes_ref() || Key::new(key, read_ts) > self.last_key() {
            return false;
        }
        if let Some(bloom) = &self.bloom {
            return bloom.may_contain_key(key);
        }
        true
    }

    /// Returns the smallest timestamped key stored in this SSTable.
    pub fn first_key(&self) -> KeySlice<'_> {
        self.first_key.as_key_slice()
    }

    /// Returns the largest timestamped key stored in this SSTable.
    pub fn last_key(&self) -> KeySlice<'_> {
        self.last_key.as_key_slice()
    }

    /// Returns this SSTable's unique identifier (`<sst_id>.sst`).
    pub fn sst_id(&self) -> usize {
        self.sst_id
    }

    /// Returns the total on-disk byte size of this SSTable file.
    pub fn size(&self) -> u64 {
        self.file_object.size
    }

    /// Returns the number of data blocks indexed in `block_metas`.
    pub fn num_blocks(&self) -> usize {
        self.block_metas.len()
    }

    /// Returns the index of the candidate data block that may contain `key` using binary search
    /// over `block_metas` (`first_key` sorted ascending by `user_key ASC, ts DESC`).
    ///
    /// Returns `0` if `key` precedes block `0`'s first key (or if `block_metas` is empty).
    pub fn find_block_index(&self, key: KeySlice<'_>) -> usize {
        self.block_metas
            .partition_point(|bm| bm.last_key.as_key_slice() < key)
    }

    /// Reads, verifies, and decodes the data block at `block_idx` directly from disk.
    ///
    /// Each on-disk block span `[start..end]` (where `end` is the next block's offset or
    /// `meta_offset` for the final block) is framed as:
    ///
    /// ```text
    /// +---------------------------------------+--------------+
    /// |       encoded Block bytes             | crc32 (u32)  |
    /// +---------------------------------------+--------------+
    /// |<--------- covered by crc32 ---------->|
    /// ```
    ///
    /// Returns `InvalidInput` if `block_idx` is out of range, or `Corruption` if block offsets are
    /// non-monotonic, the frame is `< 4` bytes, the CRC32 mismatches, or [`Block::decode`] fails.
    pub fn read_block(&self, block_idx: usize) -> Result<Arc<Block>> {
        require!(
            block_idx < self.block_metas.len(),
            InvalidInput,
            "block index `>=` metadata length"
        );
        let start = self.block_metas[block_idx].offset;
        let end = self
            .block_metas
            .get(block_idx + 1)
            .map(|bm| bm.offset)
            .unwrap_or(self.meta_offset);
        require!(
            start < end,
            Corruption,
            "next block's offset less than current"
        );
        let block = self.file_object.read(start, end - start)?;
        require!(block.len() >= 4, Corruption, "block smaller than required");
        let disk_crc = (&block[block.len() - 4..]).get_u32();
        let block = &block[..block.len() - 4];
        let curr_crc = crc32fast::hash(block);
        require!(disk_crc == curr_crc, Corruption, "crc mismatch");
        Ok(Arc::new(Block::decode(block)?))
    }

    /// Reads the data block at `block_idx` via the shared `BlockCache` keyed by
    /// `(sst_id, block_idx)`, falling back to [`read_block`](Self::read_block) on cache misses or
    /// when caching is disabled.
    ///
    /// Concurrent misses on the same `(sst_id, block_idx)` are coalesced by `moka::try_get_with`,
    /// converting any shared `Arc<StorageError>` back via `StorageError::from_arc`.
    pub fn read_block_cached(&self, block_idx: usize) -> Result<Arc<Block>> {
        if let Some(cache) = &self.block_cache {
            cache
                .try_get_with((self.sst_id, block_idx), || self.read_block(block_idx))
                .map_err(StorageError::from_arc)
        } else {
            self.read_block(block_idx)
        }
    }
}
