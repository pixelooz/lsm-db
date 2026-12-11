use crate::error::{Result, yeet};
use crate::key::ValueRef;

use super::StorageIterator;

/// Defensive wrapper around any [`StorageIterator`] enforcing sticky exhaustion
/// and sticky error poisoning at API boundaries.
pub struct FusedIterator<I: StorageIterator> {
    iter: I,
    has_errored: bool,
}

impl<I: StorageIterator> FusedIterator<I> {
    /// Wraps `iter` with `has_errored = false`.
    pub fn new(iter: I) -> Self {
        Self {
            iter,
            has_errored: false,
        }
    }
}

impl<I: StorageIterator> StorageIterator for FusedIterator<I> {
    #[rustfmt::skip] // cause it looks ugly with fmt.
    type KeyType<'a> = I::KeyType<'a> where I: 'a;

    fn key(&self) -> Self::KeyType<'_> {
        assert!(self.is_valid(), "invalid access to iterator");
        self.iter.key()
    }

    fn value(&self) -> ValueRef<'_> {
        assert!(self.is_valid(), "invalid access to iterator");
        self.iter.value()
    }

    fn is_valid(&self) -> bool {
        !self.has_errored && self.iter.is_valid()
    }

    fn next(&mut self) -> Result<()> {
        if self.has_errored {
            yeet!(InvalidInput, "iter has already errored")
        }
        if !self.is_valid() {
            return Ok(());
        }
        if let Err(err) = self.iter.next() {
            self.has_errored.toggle();
            return Err(err);
        }
        Ok(())
    }

    fn num_active_iterators(&self) -> usize {
        self.iter.num_active_iterators()
    }
}
