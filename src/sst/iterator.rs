use std::sync::Arc;

use crate::{
    block::BlockIterator, error::Result, iterator::StorageIterator, key::KeySlice, sst::SsTable,
};

/// Cursor-style iterator over all sorted `(key, ts, value)` entries in an [`SsTable`].
///
/// Steps through data blocks lazily one at a time via the SSTable's block cache, delegating
/// intra-block positioning and decoding to [`BlockIterator`].
pub struct SsTableIterator {
    /// Backing SSTable providing block metadata and cached block reads.
    sst: Arc<SsTable>,
    /// Active iterator positioned within the currently loaded data block.
    block_iter: Option<BlockIterator>,
    /// Index of the currently loaded block in `sst.block_metas` (`sst.num_blocks()` when exhausted).
    block_index: usize,
}

impl SsTableIterator {
    /// Opens an [`SsTableIterator`] positioned at the first entry of block `0`.
    ///
    /// Returns an error if reading or decoding block `0` fails.
    pub fn create_and_seek_to_first(sst: Arc<SsTable>) -> Result<Self> {
        let block = sst.read_block_cached(0)?;
        let block_iter = BlockIterator::create_and_seek_to_first(block);
        Ok(Self {
            sst,
            block_iter: Some(block_iter),
            block_index: 0,
        })
    }

    /// Opens an [`SsTableIterator`] positioned at the first entry whose key is `>= key`
    /// (sorted by user key ascending, timestamp descending), or invalid if none exists.
    ///
    /// Returns an error if reading or decoding the target block fails.
    pub fn create_and_seek_to_key(sst: Arc<SsTable>, key: KeySlice<'_>) -> Result<Self> {
        let (index, iter) = Self::seek_to_key_inner(&sst, key)?;
        Ok(Self {
            sst,
            block_iter: iter,
            block_index: index,
        })
    }

    /// Repositions this iterator at the first entry whose key is `>= key`, or invalid if none
    /// exists in the table.
    pub fn seek_to_key(&mut self, key: KeySlice<'_>) -> Result<()> {
        match Self::seek_to_key_inner(&self.sst, key) {
            Ok((index, iter)) => {
                self.block_index = index;
                self.block_iter = iter;
                Ok(())
            }
            Err(err) => {
                self.block_index = self.sst.num_blocks();
                self.block_iter = None;
                Err(err)
            }
        }
    }

    /// Repositions this iterator at the first entry of block `0`.
    pub fn seek_to_first(&mut self) -> Result<()> {
        if self.sst.num_blocks() == 0 {
            self.block_index = 0;
            self.block_iter = None;
            return Ok(());
        }
        match self.sst.read_block_cached(0) {
            Ok(block) => {
                let iter = BlockIterator::create_and_seek_to_first(block);
                self.block_index = 0;
                self.block_iter = Some(iter);
                Ok(())
            }
            Err(err) => {
                self.block_index = self.sst.num_blocks();
                self.block_iter = None;
                Err(err)
            }
        }
    }

    /// Finds the candidate block via [`SsTable::find_block_index`] and seeks to the first entry
    /// `>= key`.
    ///
    /// If `key` falls strictly after the candidate block's last entry (for example in a gap
    /// between blocks), advances to the next block when one exists.
    fn seek_to_key_inner(
        sst: &SsTable,
        key: KeySlice<'_>,
    ) -> Result<(usize, Option<BlockIterator>)> {
        let mut block_index = sst.find_block_index(key);
        if sst.num_blocks() <= block_index {
            return Ok((sst.num_blocks(), None));
        }
        let block = sst.read_block_cached(block_index)?;
        let mut block_iter = BlockIterator::create_and_seek_to_key(block, key);
        if block_iter.is_valid() {
            return Ok((block_index, Some(block_iter)));
        }
        block_index += 1;
        if sst.num_blocks() <= block_index {
            return Ok((block_index, None));
        }
        let block = sst.read_block_cached(block_index)?;
        block_iter = BlockIterator::create_and_seek_to_first(block);
        Ok((block_index, Some(block_iter)))
    }
}

impl StorageIterator for SsTableIterator {
    type KeyType<'a> = KeySlice<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        self.block_iter.as_ref().expect("is valid").key()
    }

    fn value(&self) -> crate::key::ValueRef<'_> {
        self.block_iter.as_ref().expect("is valid").value()
    }

    fn is_valid(&self) -> bool {
        self.block_iter
            .as_ref()
            .is_some_and(BlockIterator::is_valid)
    }

    fn next(&mut self) -> Result<()> {
        let block_iter = match self.block_iter.as_mut() {
            Some(iter) if iter.is_valid() => iter,
            _ => return Ok(()),
        };
        block_iter.next();
        if block_iter.is_valid() {
            return Ok(());
        }
        self.block_index += 1;
        if self.block_index >= self.sst.num_blocks() {
            self.block_iter = None;
            return Ok(());
        }
        match self.sst.read_block_cached(self.block_index) {
            Ok(block) => {
                let iter = BlockIterator::create_and_seek_to_first(block);
                self.block_iter = Some(iter);
                Ok(())
            }
            Err(err) => {
                self.block_index = self.sst.num_blocks();
                self.block_iter = None;
                Err(err)
            }
        }
    }
}
