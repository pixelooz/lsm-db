pub mod concat_iterator;
pub mod fused_iterator;
pub mod merge_iterator;
pub mod two_merge_iterator;

pub use concat_iterator::SstConcatIterator;
pub use fused_iterator::FusedIterator;
pub use merge_iterator::MergeIterator;
pub use two_merge_iterator::TwoMergeIterator;

use crate::{error::Result, key::ValueRef};

/// Cursor-style iterator shared across every storage layer (memtables, blocks, SSTs, and merged views).
///
/// Unlike Rust's [`Iterator`], which yields owned items on every step, `StorageIterator` acts
/// like a RocksDB-style cursor: it points at one entry at a time, lets callers borrow the current
/// key and value without allocating, and advances explicitly via [`next`](Self::next).
///
/// # Contract
///
/// - Newly created iterators must already be positioned at the first matching entry (or invalid
///   if empty). Callers should check [`is_valid`](Self::is_valid) before reading [`key`](Self::key)
///   or [`value`](Self::value).
/// - Keys are yielded in sorted ascending order (for timestamped keys: user key ascending, then
///   timestamp descending).
/// - Calling [`key`](Self::key) or [`value`](Self::value) when [`is_valid`](Self::is_valid) is
///   `false` is a contract violation and may panic.
/// - Unless wrapped in a fused iterator, calling [`next`](Self::next) after exhaustion or an error
///   is unspecified and may panic.
pub trait StorageIterator {
    /// Borrowed key type yielded by [`key`](Self::key).
    ///
    /// Uses a GAT so internal iterators can borrow a [`KeySlice`](crate::key::Key) (key + ts)
    /// while user-facing iterators can yield plain `&[u8]` user keys, all without cloning.
    type KeyType<'a>: PartialEq + Eq + PartialOrd + Ord
    where
        Self: 'a;

    /// Returns the key at the current cursor position.
    ///
    /// Must only be called while [`is_valid`](Self::is_valid) is `true`.
    fn key(&self) -> Self::KeyType<'_>;

    /// Returns the value (or deletion tombstone) at the current cursor position.
    ///
    /// Internal iterators surface tombstones as [`ValueRef::Delete`](crate::key::ValueRef::Delete)
    /// so newer versions still shadow older ones; user-facing iterators filter them out.
    /// Must only be called while [`is_valid`](Self::is_valid) is `true`.
    fn value(&self) -> ValueRef<'_>;

    /// Returns `true` if the cursor points to a valid entry, or `false` if exhausted or errored.
    fn is_valid(&self) -> bool;

    /// Advances the cursor to the next entry.
    ///
    /// Returns `Err` if reading the next entry from disk or decoding a block fails. On error, the
    /// iterator should no longer be treated as valid.
    fn next(&mut self) -> Result<()>;

    /// Returns the number of underlying active iterators (e.g., open memtable or SST iterators)
    /// backing this cursor.
    ///
    /// Leaf iterators default to `1`; composite iterators (`MergeIterator`, `TwoMergeIterator`)
    /// sum their active children so tests and metrics can inspect read fan-out.
    fn num_active_iterators(&self) -> usize {
        1
    }
}
