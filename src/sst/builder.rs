use std::{mem, path::Path, sync::Arc};

use anyhow::Context;
use bytes::BufMut;

use crate::{
    block::BlockBuilder,
    error::{Result, require, yeet},
    key::{KeySlice, ValueRef},
    sst::{BlockCache, BlockMeta, Bloom, FileObject, MAGIC_NUMBER, SsTable, VERSION_NUMBER},
};

/// Incrementally builds an immutable on-disk [`SsTable`] from sorted `(key, ts, value)` entries.
///
/// Entries are streamed into an active [`BlockBuilder`]. Whenever a new entry would push the
/// active block past `block_size`, the block is finalized and appended to `encoded_data` along
/// with its trailing CRC32 checksum, and its [`BlockMeta`] index entry is recorded.
///
/// # Data Section Wire Layout (big-endian)
///
/// Each finalized block written to `encoded_data` is framed as:
///
/// ```text
/// +---------------------------------------+--------------+
/// |       encoded Block bytes             | crc32 (u32)  |
/// +---------------------------------------+--------------+
/// |<--------- covered by crc32 ---------->|
/// ```
///
/// When completed, [`SsTable`] appends the metadata section ([`BlockMeta::encode`]), the bloom
/// filter section (`Bloom::encode`), and the 36-byte footer (`SST_FOOTER_SIZE`) documented on
/// [`SsTable`].
pub struct SsTableBuilder {
    /// Concatenated serialized data blocks finalized so far, each followed by a 4-byte BE CRC32.
    encoded_data: Vec<u8>,
    /// Active builder accumulating entries for the current (not-yet-finalized) data block.
    builder: BlockBuilder,
    /// Metadata index entries (`first_key`, `offset`, `last_key`) for all finalized blocks.
    block_metas: Vec<BlockMeta>,
    /// Soft target size in bytes for each encoded data block.
    block_size: usize,
    /// Collected 32-bit user-key hashes used to construct the SSTable's bloom filter on `build`.
    key_hashes: Vec<u32>,
    /// Highest MVCC timestamp observed across entries added to this SSTable so far.
    max_ts: u64,
}

impl SsTableBuilder {
    /// Creates an empty [`SsTableBuilder`] targeting `block_size` bytes per data block.
    pub fn new(block_size: usize) -> Self {
        Self {
            encoded_data: Vec::new(),
            builder: BlockBuilder::new(block_size),
            block_metas: Vec::new(),
            block_size,
            key_hashes: Vec::new(),
            max_ts: 0,
        }
    }

    /// Returns `true` if no entries have been added to either finalized blocks or the active block.
    pub fn is_empty(&self) -> bool {
        self.builder.is_empty() && self.encoded_data.is_empty()
    }

    /// Returns the approximate byte size of the SSTable's data section, including the active
    /// block's estimated size and its trailing 4-byte CRC32.
    ///
    /// Note: ignores metadata, bloom filter, and footer overhead since data blocks dominate the
    /// total table size.
    pub fn estimated_size(&self) -> usize {
        self.encoded_data.len() + self.builder.estimated_size() + 4
    }

    /// Appends a timestamped `(curr_key, value)` entry to the SSTable in strictly ascending
    /// [`Key`](crate::key::Key) order (`user_key ASC, ts DESC`).
    ///
    /// Records the user key's 32-bit hash for the bloom filter and tracks `max_ts`. If the active
    /// [`BlockBuilder`] is full (`Ok(false)`), finalizes it via `conclude_block`, starts a fresh
    /// block, and inserts the entry there.
    ///
    /// Returns `InvalidInput` if keys are out of order or if [`BlockBuilder::add`] rejects the
    /// key/value.
    pub fn add(&mut self, curr_key: KeySlice<'_>, value: ValueRef<'_>) -> Result<()> {
        if let Some(prev_key) = self
            .builder
            .last_key()
            .or_else(|| self.block_metas.last().map(|bm| bm.last_key.as_key_slice()))
        {
            require!(
                prev_key < curr_key,
                InvalidInput,
                "keys must be strictly increasing"
            );
        }
        let key_hash = farmhash::fingerprint32(curr_key.bytes_ref());
        if self.builder.add(curr_key, value)? {
            self.key_hashes.push(key_hash);
            self.max_ts = self.max_ts.max(curr_key.ts());
            return Ok(());
        }
        self.conclude_block()?;
        assert!(
            self.builder.add(curr_key, value)?,
            "new block must have space for first entry"
        );
        self.key_hashes.push(key_hash);
        self.max_ts = self.max_ts.max(curr_key.ts());
        Ok(())
    }

    /// Finalizes the active [`BlockBuilder`], encodes it with a trailing big-endian CRC32,
    /// appends it to `encoded_data`, and records its [`BlockMeta`] entry.
    ///
    /// Replaces `self.builder` with a fresh empty builder targeting `self.block_size`.
    fn conclude_block(&mut self) -> Result<()> {
        let offset = u64::try_from(self.encoded_data.len()).context("usize didn't fit u64")?;
        let new_builder = BlockBuilder::new(self.block_size);
        let mut old_builder = mem::replace(&mut self.builder, new_builder);
        let block_meta = BlockMeta {
            first_key: mem::take(&mut old_builder.first_key),
            offset,
            last_key: mem::take(&mut old_builder.last_key),
        };
        let block = old_builder.build()?;
        let encoded_block = block.encode();
        let crc_hash = crc32fast::hash(&encoded_block);
        self.encoded_data.extend_from_slice(&encoded_block);
        self.encoded_data.put_u32(crc_hash);
        self.block_metas.push(block_meta);
        Ok(())
    }

    /// Finalizes the remaining active block, writes the full SSTable sections (`data`, `meta`,
    /// `bloom`, 36-byte footer), and returns the opened [`SsTable`].
    ///
    /// Returns `InvalidInput` if no entries have been added.
    pub fn build<P: AsRef<Path>>(
        mut self,
        path: P,
        sst_id: usize,
        block_cache: Option<Arc<BlockCache>>,
    ) -> Result<SsTable> {
        if self.encoded_data.is_empty() && self.builder.is_empty() {
            yeet!(InvalidInput, "cannot build an empty builder");
        }
        if !self.builder.is_empty() {
            self.conclude_block()?;
        }
        let Some(first_block) = self.block_metas.first() else {
            yeet!(InvalidInput, "no metadata present for blocks");
        };
        let Some(last_block) = self.block_metas.last() else {
            yeet!(InvalidInput, "no metadata present for blocks")
        };
        let meta_offset = self.encoded_data.len();
        BlockMeta::encode(&self.block_metas, &mut self.encoded_data)?;
        let bloom_offset = self.encoded_data.len();
        // 1% target false-positive rate (~10 bits per key).
        let bits_per_key = Bloom::bloom_bits_per_key(0.01);
        let bloom = Bloom::build_from_key_hashes(&self.key_hashes, bits_per_key);
        bloom.encode(&mut self.encoded_data);
        let meta_offset = u64::try_from(meta_offset).context("usize doesn't fit u64")?;
        let bloom_offset = u64::try_from(bloom_offset).context("usize doesn't fit u64")?;

        // Footer field order must match SsTable::open; CRC32 covers only these 32 bytes.
        let footer_offset = self.encoded_data.len();
        self.encoded_data.put_u64(meta_offset);
        self.encoded_data.put_u64(bloom_offset);
        self.encoded_data.put_u64(self.max_ts);
        self.encoded_data.put_u32(VERSION_NUMBER);
        self.encoded_data.put_u32(MAGIC_NUMBER);

        let crc_hash = crc32fast::hash(&self.encoded_data[footer_offset..]);
        self.encoded_data.put_u32(crc_hash);
        let file_object = FileObject::create_write(path.as_ref(), &self.encoded_data)?;
        let first_key = first_block.first_key.clone();
        let last_key = last_block.last_key.clone();
        Ok(SsTable {
            block_metas: self.block_metas,
            file_object,
            meta_offset,
            bloom: Some(bloom),
            first_key,
            sst_id,
            last_key,
            block_cache,
            max_ts: self.max_ts,
        })
    }
}
