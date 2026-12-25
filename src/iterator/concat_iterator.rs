use std::{mem::DropGuard, sync::Arc};

use crate::{
    error::{Result, require},
    iterator::StorageIterator,
    key::KeySlice,
    sst::{SsTable, SsTableIterator},
};

/// Lazily iterates across a sequence of sorted, non-overlapping [`SsTable`]s (such as a single
/// leveled run in L1..=L_max) as one ordered stream.
///
/// Only the active [`SsTableIterator`] is opened at any given time; subsequent SSTables are
/// opened on demand once the current one is exhausted.
///
/// # Preconditions
///
/// Validated at construction by `validate_sst`:
/// - Each SSTable satisfies `first_key <= last_key`.
/// - Adjacent SSTables are strictly ordered and non-overlapping (`prev.last_key < next.first_key`,
///   under `user_key ASC, ts DESC`).
#[derive(Default)]
pub struct SstConcatIterator {
    /// Active iterator over the current SSTable, or `None` when empty or exhausted.
    current: Option<SsTableIterator>,
    /// Index of the next SSTable in `ss_tables` to open once `current` is exhausted.
    next_sst_idx: usize,
    /// Ordered, non-overlapping SSTables backing this iterator.
    ss_tables: Vec<Arc<SsTable>>,
}

impl SstConcatIterator {
    /// Creates an [`SstConcatIterator`] positioned at the first entry of the first non-empty
    /// SSTable in `ss_tables` (or invalid if `ss_tables` is empty or all tables are exhausted).
    ///
    /// Returns `InvalidInput` if `ss_tables` violates the ordering/non-overlap preconditions, or
    /// propagates any block read/decode error from opening the initial SSTable.
    pub fn create_and_seek_to_first(ss_tables: Vec<Arc<SsTable>>) -> Result<Self> {
        if ss_tables.is_empty() {
            return Ok(Self::default());
        }
        validate_sst(&ss_tables)?;
        let sst = Arc::clone(&ss_tables[0]);
        let sst_iter = SsTableIterator::create_and_seek_to_first(sst)?;
        let mut concat_iter = Self {
            current: Some(sst_iter),
            next_sst_idx: 1,
            ss_tables,
        };
        concat_iter.move_until_valid()?;
        Ok(concat_iter)
    }

    /// Creates an [`SstConcatIterator`] positioned at the first entry whose key is `>= key`
    /// (under `user_key ASC, ts DESC`), or invalid if no such entry exists.
    ///
    /// Uses `partition_point(|sst| sst.last_key() < key)` to skip any SSTable whose range ends
    /// strictly before `key` without opening it. Returns `InvalidInput` if `ss_tables` violates
    /// the ordering/non-overlap preconditions, or propagates any block read/decode error.
    pub fn create_and_seek_to_key(ss_tables: Vec<Arc<SsTable>>, key: KeySlice<'_>) -> Result<Self> {
        if ss_tables.is_empty() {
            return Ok(Self::default());
        }
        validate_sst(&ss_tables)?;
        let sst_index = ss_tables.partition_point(|sst| sst.last_key() < key);
        if ss_tables.len() <= sst_index {
            return Ok(Self {
                next_sst_idx: ss_tables.len(),
                ss_tables,
                current: None,
            });
        }
        let sst = Arc::clone(&ss_tables[sst_index]);
        let sst_iter = SsTableIterator::create_and_seek_to_key(sst, key)?;
        let mut concat_iter = Self {
            current: Some(sst_iter),
            next_sst_idx: sst_index + 1,
            ss_tables,
        };
        concat_iter.move_until_valid()?;
        Ok(concat_iter)
    }

    /// Advances across SSTables until `current` points at a valid entry or `ss_tables` is
    /// exhausted (setting `current` to `None`).
    fn move_until_valid(&mut self) -> Result<()> {
        let mut iter = DropGuard::new(self, |inner| {
            inner.current = None;
            inner.next_sst_idx = inner.ss_tables.len();
        });
        while let Some(curr_iter) = iter.current.as_ref() {
            if curr_iter.is_valid() {
                break;
            }
            if iter.next_sst_idx >= iter.ss_tables.len() {
                iter.current = None;
                break;
            }
            let sst = Arc::clone(&iter.ss_tables[iter.next_sst_idx]);
            let next_iter = SsTableIterator::create_and_seek_to_first(sst)?;
            iter.next_sst_idx += 1;
            iter.current = Some(next_iter);
        }
        DropGuard::dismiss(iter);
        Ok(())
    }
}

/// Validates that every SSTable has `first_key <= last_key` and that consecutive SSTables are
/// strictly increasing and non-overlapping (`win[0].last_key() < win[1].first_key()`).
fn validate_sst(ss_tables: &[Arc<SsTable>]) -> Result<()> {
    require!(
        ss_tables
            .iter()
            .all(|sst| sst.first_key() <= sst.last_key()),
        InvalidInput,
        "first key is larger than the last key"
    );
    require!(
        ss_tables
            .windows(2)
            .all(|win| win[0].last_key() < win[1].first_key()),
        InvalidInput,
        "keys between ss_tables are not strictly increasing"
    );
    Ok(())
}

impl StorageIterator for SstConcatIterator {
    type KeyType<'a> = KeySlice<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        self.current.as_ref().expect("is valid").key()
    }

    fn value(&self) -> crate::key::ValueRef<'_> {
        self.current.as_ref().expect("is valid").value()
    }

    fn is_valid(&self) -> bool {
        self.current.is_some()
    }

    fn next(&mut self) -> Result<()> {
        let iter = match self.current.as_mut() {
            Some(iter) => iter,
            None => return Ok(()),
        };
        if let Err(err) = iter.next() {
            self.current = None;
            return Err(err);
        }
        self.move_until_valid()
    }

    fn num_active_iterators(&self) -> usize {
        usize::from(self.current.is_some())
    }
}
