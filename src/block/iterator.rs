use std::{
    cmp::{self},
    sync::Arc,
};

use bytes::Buf;

use crate::{
    block::{Block, KIND_DELETE, KIND_PUT},
    key::{KeySlice, KeyVec, ValueRef},
};

/// Cursor-style iterator over the sorted entries inside a single [`Block`].
///
/// Reconstructs prefix-compressed keys into `curr_key` and slices live values
/// directly out of `block.data` via `value_range`.
///
/// # Entry Byte Layout (`Put`)
///
/// ```text
/// offset + 0..2                     : overlap_len (u16)
/// offset + 2..4                     : rest_len (u16)
/// offset + 4..4 + rest_len          : rest_key
/// offset + 4 + rest_len .. +8       : ts (u64)
/// offset + 12 + rest_len            : kind (1u8 = Put, 0u8 = Delete)
/// offset + 13 + rest_len .. +2      : val_len (u16, Put only)
/// offset + 15 + rest_len .. +val_len: val (Put only)
/// ```
pub struct BlockIterator {
    /// Backing block being iterated (typically shared from the block cache).
    block: Arc<Block>,

    /// Decoded key at the current cursor position; empty when the iterator is invalid.
    curr_key: KeyVec,

    /// Current entry index into `block.offsets` (`block.offsets.len()` when exhausted).
    index: usize,

    /// Byte slice `[start..end]` within `block.data` for a `Put` value, or `None` for a
    /// `Delete` tombstone / invalid cursor.
    value_range: Option<(usize, usize)>,
}

impl BlockIterator {
    /// Creates a [`BlockIterator`] positioned at the first entry whose key is `>= key`
    /// (sorted by user key ascending, timestamp descending), or invalid if none exists.
    pub fn create_and_seek_to_key(block: Arc<Block>, key: KeySlice<'_>) -> Self {
        let mut iter = Self {
            curr_key: KeyVec::empty(),
            block,
            index: 0,
            value_range: None,
        };
        iter.seek_to_key(key);
        iter
    }

    /// Creates a [`BlockIterator`] positioned at the first entry in `block`.
    pub fn create_and_seek_to_first(block: Arc<Block>) -> Self {
        let mut iter = Self {
            curr_key: KeyVec::empty(),
            block,
            index: 0,
            value_range: None,
        };
        iter.seek_to_index(0);
        iter
    }

    /// Returns the value (or [`ValueRef::Delete`] tombstone) at the current cursor position.
    ///
    /// # Panics
    /// Panics if `!self.is_valid()`.
    pub fn value(&self) -> ValueRef<'_> {
        assert!(self.is_valid(), "invalid access to iterator");
        match self.value_range {
            Some((start, end)) => ValueRef::Put(&self.block.data[start..end]),
            None => ValueRef::Delete,
        }
    }

    /// Advances the cursor to the next entry in the block (no-op if already invalid).
    pub fn next(&mut self) {
        if !self.is_valid() {
            return;
        }
        self.seek_to_index(self.index + 1);
    }

    /// Returns the decoded key and timestamp at the current cursor position.
    ///
    /// # Panics
    /// Panics if `!self.is_valid()`.
    pub fn key(&self) -> KeySlice<'_> {
        assert!(self.is_valid(), "invalid access to iterator");
        self.curr_key.as_key_slice()
    }

    /// Returns `true` if the cursor points to a valid entry within `block.offsets`.
    pub fn is_valid(&self) -> bool {
        self.index < self.block.offsets.len()
    }

    /// Marks the iterator as exhausted/invalid at the end of the block.
    fn exhaust_state(&mut self) {
        self.curr_key.clear();
        self.value_range = None;
        self.index = self.block.offsets.len();
    }

    /// Binary-searches `block.offsets` and positions the cursor at the first entry `>= key`
    /// (or invalid if all entries in the block are smaller than `key`).
    pub fn seek_to_key(&mut self, key: KeySlice<'_>) {
        let (mut low, mut high) = (0, self.block.offsets.len());
        while low < high {
            let mid = low + (high - low) / 2;
            self.seek_to_index(mid);
            match self.key().cmp(&key) {
                cmp::Ordering::Less => low = mid + 1,
                cmp::Ordering::Equal => return,
                cmp::Ordering::Greater => high = mid,
            }
        }
        self.seek_to_index(low);
    }

    /// Decodes the entry at `index` into `curr_key` and `value_range`, or exhausts the iterator
    /// if `index >= self.block.offsets.len()`.
    pub fn seek_to_index(&mut self, index: usize) {
        if self.block.offsets.len() <= index {
            self.exhaust_state();
            return;
        }
        self.index = index;
        let offset = usize::from(self.block.offsets[index]);
        let mut curr_block = &self.block.data[offset..];
        let overlap_len = usize::from(curr_block.get_u16());
        let rest_len = usize::from(curr_block.get_u16());
        self.curr_key.clear();
        // Entry 0 always starts at byte 0 with `overlap_len = 0`, so its key bytes begin at `data[4..]`.
        self.curr_key
            .append_user_key(&self.block.data[4..4 + overlap_len]);
        self.curr_key.append_user_key(&curr_block[..rest_len]);
        curr_block.advance(rest_len);
        self.curr_key.set_ts(curr_block.get_u64());
        match curr_block.get_u8() {
            KIND_DELETE => self.value_range = None,
            KIND_PUT => {
                let val_len = usize::from(curr_block.get_u16());
                let start = offset + 15 + rest_len;
                let end = start + val_len;
                self.value_range = Some((start, end));
            }
            _ => unreachable!("unexpected value kind"),
        }
    }
}
