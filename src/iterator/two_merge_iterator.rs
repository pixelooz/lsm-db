use crate::error::Result;
use crate::key::ValueRef;

use super::StorageIterator;

/// Merges two heterogeneous [`StorageIterator`]s sharing the same `KeyType<'a>`.
///
/// Entries are yielded in ascending `KeyType` order; on exact-key ties, `a` takes
/// precedence and `b`'s duplicate entry is skipped. Does not strip tombstones or
/// filter by MVCC `read_ts`.
///
/// # Precondition
/// `a` and `b` must each individually yield entries in strictly ascending key order
/// (no internal duplicate keys within `a` alone or `b` alone).
pub struct TwoMergeIterator<A: StorageIterator, B: StorageIterator> {
    a: A,
    b: B,
    choose_a: bool,
}

impl<A, B> TwoMergeIterator<A, B>
where
    A: 'static + StorageIterator,
    B: 'static + for<'a> StorageIterator<KeyType<'a> = A::KeyType<'a>>,
{
    /// Creates a `TwoMergeIterator` positioned at the smallest entry across `a` and `b`.
    ///
    /// If `a` and `b` start on the exact same key, advances `b` once so `a` wins the tie.
    ///
    /// # Errors
    /// Propagates any error returned by `b.next()` when resolving an initial tie.
    pub fn create(a: A, b: B) -> Result<Self> {
        let mut iter = Self {
            a,
            b,
            choose_a: false,
        };
        iter.skip_b()?;
        iter.choose_a = Self::choose_a(&iter.a, &iter.b);
        Ok(iter)
    }

    /// Selects the active child under the invariant that `a` and `b` are not tied:
    /// - `!a.is_valid()` -> `false`
    /// - `!b.is_valid()` -> `true`
    /// - both valid -> `a.key() < b.key()`
    fn choose_a(a: &A, b: &B) -> bool {
        if !a.is_valid() {
            return false;
        }
        if !b.is_valid() {
            return true;
        }
        a.key() < b.key()
    }

    /// If both `a` and `b` are valid and point to the same key, advances `b` by one step.
    ///
    /// # Errors
    /// Propagates any error returned by `b.next()`.
    fn skip_b(&mut self) -> Result<()> {
        if self.a.is_valid() && self.b.is_valid() && self.a.key() == self.b.key() {
            self.b.next()?;
        }
        Ok(())
    }
}

impl<A, B> StorageIterator for TwoMergeIterator<A, B>
where
    A: 'static + StorageIterator,
    B: 'static + for<'a> StorageIterator<KeyType<'a> = A::KeyType<'a>>,
{
    type KeyType<'a> = A::KeyType<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        if self.choose_a {
            self.a.key()
        } else {
            self.b.key()
        }
    }

    fn value(&self) -> ValueRef<'_> {
        if self.choose_a {
            self.a.value()
        } else {
            self.b.value()
        }
    }

    fn is_valid(&self) -> bool {
        if self.choose_a {
            self.a.is_valid()
        } else {
            self.b.is_valid()
        }
    }

    fn next(&mut self) -> Result<()> {
        if !self.is_valid() {
            return Ok(());
        }
        if self.choose_a {
            self.a.next()?;
        } else {
            self.b.next()?;
        }
        self.skip_b()?;
        self.choose_a = Self::choose_a(&self.a, &self.b);
        Ok(())
    }

    fn num_active_iterators(&self) -> usize {
        self.a.num_active_iterators() + self.b.num_active_iterators()
    }
}
