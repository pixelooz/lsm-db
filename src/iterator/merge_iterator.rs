use std::{
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, binary_heap::PeekMut},
    mem,
};

use crate::{
    error::Result,
    iterator::StorageIterator,
    key::{KeySlice, ValueRef},
};

/// Ties each boxed child iterator to its priority index so newer sources win key ties.
struct HeapWrapper<I: StorageIterator>(usize, Box<I>);

impl<I: StorageIterator> PartialEq for HeapWrapper<I> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1.key() == other.1.key()
    }
}

impl<I: StorageIterator> Eq for HeapWrapper<I> {}

impl<I: StorageIterator> Ord for HeapWrapper<I> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.1
            .key()
            .cmp(&other.1.key())
            .then_with(|| self.0.cmp(&other.0))
    }
}

impl<I: StorageIterator> PartialOrd for HeapWrapper<I> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Merges multiple sorted iterators of the same type into a single sorted stream.
///
/// When multiple iterators contain the same `(user_key, ts)` key, the entry from the iterator
/// with the smallest index in the input list wins and duplicate keys from later iterators are
/// skipped. Keeps the winning iterator in `current` outside the min-heap so advancing doesn't
/// require popping and re-pushing on every step.
pub struct MergeIterator<I: StorageIterator> {
    iters: BinaryHeap<Reverse<HeapWrapper<I>>>,
    current: Option<HeapWrapper<I>>,
}

impl<I: StorageIterator> MergeIterator<I> {
    /// Builds a [`MergeIterator`] from `iters`, ordered from highest to lowest priority.
    ///
    /// Invalid (empty) iterators are discarded up front, and the iterator with the smallest
    /// starting key (breaking ties by lowest index) becomes `current`.
    pub fn create(iters: Vec<Box<I>>) -> Self {
        let mut heap_iters = BinaryHeap::new();
        for (i, iter) in iters.into_iter().enumerate() {
            if iter.is_valid() {
                heap_iters.push(Reverse(HeapWrapper(i, iter)));
            }
        }
        let current = heap_iters.pop().map(|x| x.0);
        Self {
            iters: heap_iters,
            current,
        }
    }
}

impl<I> StorageIterator for MergeIterator<I>
where
    I: 'static + for<'a> StorageIterator<KeyType<'a> = KeySlice<'a>>,
{
    type KeyType<'a> = I::KeyType<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        self.current.as_ref().expect("is_valid").1.key()
    }

    fn value(&self) -> ValueRef<'_> {
        self.current.as_ref().expect("is_valid").1.value()
    }

    fn is_valid(&self) -> bool {
        self.current.is_some()
    }

    fn next(&mut self) -> Result<()> {
        let mut current = match self.current.take() {
            Some(curr) => curr,
            None => return Ok(()),
        };
        loop {
            let mut heap_top = match self.iters.peek_mut() {
                Some(heap_top) => heap_top,
                None => break,
            };
            if current.1.key() != heap_top.0.1.key() {
                break;
            }
            match heap_top.0.1.next() {
                Err(err) => {
                    PeekMut::pop(heap_top);
                    self.iters.clear();
                    self.current = None;
                    return Err(err);
                }
                Ok(_) => {
                    if !heap_top.0.1.is_valid() {
                        PeekMut::pop(heap_top);
                    }
                }
            }
        }
        match current.1.next() {
            Err(err) => {
                self.iters.clear();
                return Err(err);
            }
            Ok(_) => {
                if !current.1.is_valid() {
                    self.current = self.iters.pop().map(|x| x.0);
                    return Ok(());
                }
            }
        }
        if let Some(mut heap_top) = self.iters.peek_mut()
            && heap_top.0 < current
        {
            mem::swap(&mut heap_top.0, &mut current);
        }
        self.current = Some(current);
        Ok(())
    }

    fn num_active_iterators(&self) -> usize {
        let total_active = self
            .iters
            .iter()
            .map(|x| x.0.1.num_active_iterators())
            .sum::<usize>();
        let curr_active = self
            .current
            .as_ref()
            .map_or(0, |x| x.1.num_active_iterators());
        total_active + curr_active
    }
}
