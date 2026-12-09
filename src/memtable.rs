use std::{
    ops::Bound,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use bytes::Bytes;
use crossbeam_skiplist::SkipMap;

use crate::{
    ensure,
    error::{Result, StorageError},
    iterator::StorageIterator,
    key::{KeyBytes, KeySlice, MAX_KEY_LEN, MAX_VAL_LEN, Value, ValueRef, map_user_bound},
    yeet,
};

/// In-memory sorted write buffer backed by a lock-free skiplist.
///
/// New writes land here before being frozen into immutable memtables and flushed to L0 SSTs.
/// Entries are keyed by `(user_key, ts)` and sorted by user key ascending, then timestamp
/// descending, so newer versions always appear first.
pub(crate) struct MemTable {
    skipmap: Arc<SkipMap<KeyBytes, Value>>,
    id: usize,
    approximate_size: AtomicUsize,
}

impl MemTable {
    /// Creates an empty memtable with the given `id` (also used as its future SST/WAL ID).
    pub fn new(id: usize) -> Self {
        Self {
            skipmap: Arc::new(SkipMap::new()),
            id,
            approximate_size: AtomicUsize::new(0),
        }
    }

    /// Returns `true` if no entries have been written to this memtable yet.
    pub fn is_empty(&self) -> bool {
        self.skipmap.is_empty()
    }

    /// Returns the approximate byte size of keys, timestamps, and values written so far.
    pub fn aproximate_size(&self) -> usize {
        self.approximate_size.load(Ordering::Relaxed)
    }

    /// Returns this memtable's unique ID.
    pub fn id(&self) -> usize {
        self.id
    }

    /// Inserts or deletes a timestamped key in the memtable and updates [`aproximate_size`](Self::aproximate_size).
    ///
    /// Rejects empty keys and keys or values exceeding [`MAX_KEY_LEN`] / [`MAX_VAL_LEN`].
    pub fn put(&self, user_key: KeySlice<'_>, value: ValueRef<'_>) -> Result<()> {
        if user_key.is_empty() || user_key.user_key_len() > MAX_KEY_LEN {
            yeet!(InvalidInput, "key either empty or too large")
        }
        if let ValueRef::Put(value) = value {
            ensure!(value.len() <= MAX_VAL_LEN, InvalidInput, "value too large")
        }
        let entry_size =
            user_key.user_key_len() + size_of::<u64>() + value.as_bytes().map_or(0, |v| v.len());
        self.skipmap
            .insert(user_key.to_key_bytes(), value.to_owned());
        self.approximate_size
            .fetch_add(entry_size, Ordering::Relaxed);
        Ok(())
    }

    /// Looks up the newest version of `user_key` with timestamp `<= read_ts`.
    ///
    /// Returns `Some(Value::Delete)` if the newest visible version is a tombstone so callers know
    /// not to fall through to older memtables or SSTs, or `None` if no matching version exists.
    pub fn get(&self, user_key: &[u8], read_ts: u64) -> Result<Option<Value>> {
        if user_key.is_empty() || user_key.len() > MAX_KEY_LEN {
            yeet!(InvalidInput, "key either empty or too large")
        }
        let key_bytes = Bytes::copy_from_slice(user_key);
        let probe = KeyBytes::new(key_bytes, read_ts);
        let Some(entry) = self.skipmap.lower_bound(Bound::Included(&probe)) else {
            return Ok(None);
        };
        if entry.key().user_key() == user_key {
            return Ok(Some(entry.value().clone()));
        }
        Ok(None)
    }

    /// Creates a [`MemTableIterator`] over the given timestamped key bounds.
    ///
    /// Callers scanning user keys should translate bounds first (e.g. via [`map_user_bound`]).
    pub fn scan(&self, lower: Bound<KeySlice<'_>>, upper: Bound<KeySlice<'_>>) -> MemTableIterator {
        let lower = lower.map(|x| x.to_key_bytes());
        let upper = upper.map(|x| x.to_key_bytes());
        let mut curr = seek_bound(&self.skipmap, &lower, &upper);
        MemTableIterator {
            skipmap: Arc::clone(&self.skipmap),
            upper,
            current: curr,
        }
    }
}

/// Finds the first entry in `map` matching `lower` that still satisfies `upper`.
fn seek_bound(
    map: &SkipMap<KeyBytes, Value>,
    lower: &Bound<KeyBytes>,
    upper: &Bound<KeyBytes>,
) -> Option<(KeyBytes, Value)> {
    let entry = match lower {
        Bound::Unbounded => map.front(),
        Bound::Included(key) => map.lower_bound(Bound::Included(key)),
        Bound::Excluded(key) => map.lower_bound(Bound::Excluded(key)),
    }?;
    if !within_upper(entry.key(), upper) {
        return None;
    }
    Some((entry.key().clone(), entry.value().clone()))
}

/// Cursor-based range iterator over a [`MemTable`].
///
/// Steps across entries by re-probing the underlying `SkipMap` on each call to the
/// [`next`](StorageIterator::next) function.
pub(crate) struct MemTableIterator {
    skipmap: Arc<SkipMap<KeyBytes, Value>>,
    upper: Bound<KeyBytes>,
    current: Option<(KeyBytes, Value)>,
}

/// Returns `true` if `user_key` does not exceed the `upper` scan bound.
pub(crate) fn within_upper(user_key: &KeyBytes, upper: &Bound<KeyBytes>) -> bool {
    match upper {
        Bound::Unbounded => true,
        Bound::Included(key) => user_key <= key,
        Bound::Excluded(key) => user_key < key,
    }
}

impl StorageIterator for MemTableIterator {
    type KeyType<'a> = KeySlice<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        self.current.as_ref().expect("is_valid").0.as_key_slice()
    }

    fn value(&self) -> ValueRef<'_> {
        self.current.as_ref().expect("is_valid").1.as_ref()
    }

    fn is_valid(&self) -> bool {
        self.current.is_some()
    }

    fn next(&mut self) -> Result<()> {
        let Some((curr_key, _)) = self.current.take() else {
            return Ok(());
        };
        let lower = &Bound::Excluded(curr_key);
        self.current = seek_bound(&self.skipmap, lower, &self.upper);
        Ok(())
    }
}
