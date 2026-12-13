use bytes::BufMut;

use crate::{
    block::{Block, KIND_DELETE, KIND_PUT},
    error::{Result, require, yeet},
    key::{KeySlice, KeyVec, MAX_KEY_LEN, MAX_VAL_LEN, ValueRef},
};

/// Incrementally builds a [`Block`] from sorted `(key, ts, value)` entries up to a target byte budget.
///
/// Keys are prefix-compressed against `first_key`. Every entry added is appended to `data` and its
/// starting byte offset is pushed to `offsets`, keeping the block layout:
///
/// ```text
/// [ Entry 0 | Entry 1 | ... | Entry N | Off 0 (u16) ... Off N (u16) | entry_count (u16) ]
/// ```
///
/// Where each entry written to `data` is big-endian:
///
/// ```text
/// Put:    [ overlap_len (u16) | rest_len (u16) | rest_key | ts (u64) | 1u8 | val_len (u16) | val ]
/// Delete: [ overlap_len (u16) | rest_len (u16) | rest_key | ts (u64) | 0u8 ]
/// ```
pub struct BlockBuilder {
    /// Starting byte offsets in `data` for each entry appended so far.
    offsets: Vec<u16>,
    /// Buffer accumulating serialized, prefix-compressed entries.
    data: Vec<u8>,
    /// First key added to the block; used as the shared prefix reference for later entries.
    first_key: KeyVec,
    /// Most recently added key in the block.
    last_key: KeyVec,
    /// Soft target size in bytes for the encoded block (entries + offset trailer + count footer).
    block_size: usize,
}

impl BlockBuilder {
    /// Appends a `(key, value)` entry to the block, returning `Ok(false)` if adding it would
    /// exceed `block_size` (or a `u16` offset limit).
    ///
    /// The very first entry is always accepted even if it alone exceeds `block_size`, so an
    /// oversized entry still fits in a single-entry block. Returns `InvalidInput` if `key` is
    /// empty or longer than `MAX_KEY_LEN`, or if a `Put` value exceeds `MAX_VAL_LEN`.
    pub fn add(&mut self, key: KeySlice<'_>, value: ValueRef<'_>) -> Result<bool> {
        if key.is_empty() || key.user_key_len() > MAX_KEY_LEN {
            yeet!(InvalidInput, "key either empty or too large");
        }
        if !key.is_empty() {
            require!(
                self.last_key.as_key_slice() < key,
                InvalidInput,
                "key is not strictly increasing"
            );
        }
        match value.as_bytes() {
            Some(items) if items.len() > MAX_VAL_LEN => {
                yeet!(InvalidInput, "value too large")
            }
            _ => {}
        }
        let first_key = self.first_key.as_key_slice();
        let overlap_len = count_overlap(first_key, key);
        let rest_len = key.user_key_len() - overlap_len;
        let entry_len = match value {
            ValueRef::Put(items) => 15 + rest_len + items.len(),
            ValueRef::Delete => 13 + rest_len,
        };
        if !self.is_empty() {
            if self.estimated_size() + entry_len + 2 > self.block_size {
                return Ok(false);
            }
            if u16::try_from(self.data.len()).is_err() {
                return Ok(false);
            }
            if u16::try_from(self.offsets.len()).is_err() {
                return Ok(false);
            }
        }
        let offset = u16::try_from(self.data.len())
            .expect("there should, either be no data or have been caught above");
        self.offsets.push(offset);
        self.data
            .put_u16(u16::try_from(overlap_len).expect("should fit u16"));
        self.data
            .put_u16(u16::try_from(rest_len).expect("should fit u16"));
        self.data.put(&key.user_key()[overlap_len..]);
        self.data.put_u64(key.ts());
        match value {
            ValueRef::Put(items) => {
                let len = u16::try_from(items.len()).expect("should fit u16");
                self.data.put_u8(KIND_PUT);
                self.data.put_u16(len);
                self.data.put(items);
            }
            ValueRef::Delete => self.data.put_u8(KIND_DELETE),
        }
        if self.first_key.is_empty() {
            self.first_key = key.to_key_vec();
        }
        self.last_key = key.to_key_vec();
        Ok(true)
    }

    /// Finalizes and returns the built [`Block`].
    ///
    /// Returns `InvalidInput` if no entries have been added yet (`Block` must be non-empty).
    pub fn build(self) -> Result<Block> {
        if self.is_empty() {
            yeet!(InvalidInput, "cannot build an empty block");
        }
        Ok(Block {
            data: self.data,
            offsets: self.offsets,
        })
    }

    /// Creates an empty [`BlockBuilder`] targeting `block_size` encoded bytes.
    pub fn new(block_size: usize) -> Self {
        Self {
            offsets: Vec::new(),
            data: Vec::new(),
            block_size,
            first_key: KeyVec::empty(),
            last_key: KeyVec::empty(),
        }
    }

    /// Returns the current encoded byte size (`data` + `u16` offsets + `u16` entry count).
    pub fn estimated_size(&self) -> usize {
        self.data.len() + self.offsets.len() * 2 + 2
    }

    /// Returns `true` if no entries have been added to this builder yet.
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Returns the last key added to this block, or `None` if the builder is empty.
    pub fn last_key(&self) -> Option<KeySlice<'_>> {
        if self.last_key.is_empty() {
            return None;
        }
        Some(self.last_key.as_key_slice())
    }

    /// Returns the first key added to this block, or `None` if the builder is empty.
    pub fn first_key(&self) -> Option<KeySlice<'_>> {
        if self.first_key.is_empty() {
            return None;
        }
        Some(self.first_key.as_key_slice())
    }
}

/// Counts the shared leading prefix byte length between `first_key` and `curr_key`'s user keys.
fn count_overlap(first_key: KeySlice<'_>, curr_key: KeySlice<'_>) -> usize {
    first_key
        .user_key()
        .iter()
        .zip(curr_key.user_key().iter())
        .take_while(|(a, b)| a == b)
        .count()
}
