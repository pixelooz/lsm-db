use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};

use bytes::Bytes;

use lsm_db::error::{Result, StorageError};
use lsm_db::iterator::{FusedIterator, MergeIterator, StorageIterator, TwoMergeIterator};
use lsm_db::key::{KeyBytes, KeySlice, Value, ValueRef};
use lsm_db::memtable::MemTable;

struct MockKeySliceIter {
    entries: Vec<(KeyBytes, Value)>,
    idx: usize,
    fail_at: Option<usize>,
    keep_valid_on_err: bool,
    has_errored: bool,
    panic_on_polled_after_exhausted: bool,
}

impl MockKeySliceIter {
    fn new(entries: Vec<(&[u8], u64, Value)>) -> Self {
        Self {
            entries: entries
                .into_iter()
                .map(|(k, ts, v)| (KeyBytes::new(Bytes::copy_from_slice(k), ts), v))
                .collect(),
            idx: 0,
            fail_at: None,
            keep_valid_on_err: false,
            has_errored: false,
            panic_on_polled_after_exhausted: false,
        }
    }

    fn with_fail_at(mut self, step: usize, keep_valid_on_err: bool) -> Self {
        self.fail_at = Some(step);
        self.keep_valid_on_err = keep_valid_on_err;
        self
    }

    fn panic_after_exhausted(mut self) -> Self {
        self.panic_on_polled_after_exhausted = true;
        self
    }
}

impl StorageIterator for MockKeySliceIter {
    type KeyType<'a> = KeySlice<'a>;

    fn key(&self) -> Self::KeyType<'_> {
        assert!(self.is_valid(), "key() called on invalid MockKeySliceIter");
        self.entries[self.idx].0.as_key_slice()
    }

    fn value(&self) -> ValueRef<'_> {
        assert!(
            self.is_valid(),
            "value() called on invalid MockKeySliceIter"
        );
        self.entries[self.idx].1.as_ref()
    }

    fn is_valid(&self) -> bool {
        if self.has_errored && !self.keep_valid_on_err {
            return false;
        }
        self.idx < self.entries.len()
    }

    fn next(&mut self) -> Result<()> {
        assert!(
            !self.has_errored,
            "next() re-polled on errored MockKeySliceIter"
        );
        if self.idx >= self.entries.len() {
            assert!(
                !self.panic_on_polled_after_exhausted,
                "next() re-polled on exhausted MockKeySliceIter"
            );
            return Ok(());
        }
        if self.fail_at == Some(self.idx) {
            self.has_errored = true;
            return Err(StorageError::Corruption("mock read failure".into()));
        }
        self.idx += 1;
        Ok(())
    }
}

/// Non-`KeySlice` mock (`KeyType<'a> = &'a [u8]`) proving `TwoMergeIterator` stays generic.
struct MockSliceIter {
    entries: Vec<(Vec<u8>, Value)>,
    idx: usize,
    fail_at: Option<usize>,
}

impl MockSliceIter {
    fn new(entries: Vec<(&[u8], Value)>) -> Self {
        Self {
            entries: entries.into_iter().map(|(k, v)| (k.to_vec(), v)).collect(),
            idx: 0,
            fail_at: None,
        }
    }

    fn with_fail_at(mut self, step: usize) -> Self {
        self.fail_at = Some(step);
        self
    }
}

impl StorageIterator for MockSliceIter {
    type KeyType<'a> = &'a [u8];

    fn key(&self) -> Self::KeyType<'_> {
        assert!(self.is_valid());
        &self.entries[self.idx].0
    }

    fn value(&self) -> ValueRef<'_> {
        assert!(self.is_valid());
        self.entries[self.idx].1.as_ref()
    }

    fn is_valid(&self) -> bool {
        self.idx < self.entries.len()
    }

    fn next(&mut self) -> Result<()> {
        if !self.is_valid() {
            return Ok(());
        }
        if self.fail_at == Some(self.idx) {
            return Err(StorageError::Corruption("mock slice failure".into()));
        }
        self.idx += 1;
        Ok(())
    }
}

fn put(s: &'static [u8]) -> Value {
    Value::Put(Bytes::from_static(s))
}

fn collect_key_slice<I>(iter: &mut I) -> Vec<(Vec<u8>, u64, Value)>
where
    I: 'static + for<'a> StorageIterator<KeyType<'a> = KeySlice<'a>>,
{
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((
            iter.key().raw_bytes_ref().to_vec(),
            iter.key().ts(),
            iter.value().to_owned(),
        ));
        iter.next().expect("unexpected iterator error");
    }
    out
}

fn collect_slice<I>(iter: &mut I) -> Vec<(Vec<u8>, Value)>
where
    I: 'static + for<'a> StorageIterator<KeyType<'a> = &'a [u8]>,
{
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((iter.key().to_vec(), iter.value().to_owned()));
        iter.next().expect("unexpected iterator error");
    }
    out
}

#[test]
fn merge_empty_mvcc_dedup_and_mid_iteration_tie_swap() {
    // Empty and all-empty children.
    for mut empty in [
        MergeIterator::<MockKeySliceIter>::create(vec![]),
        MergeIterator::create(vec![
            Box::new(MockKeySliceIter::new(vec![])),
            Box::new(MockKeySliceIter::new(vec![])),
        ]),
    ] {
        assert!(!empty.is_valid());
        assert_eq!(empty.num_active_iterators(), 0);
        empty.next().unwrap();
        assert!(!empty.is_valid());
    }

    // Mix of empty + 3 valid children exercising:
    // - immediate empty-child discard
    // - 3-way exact-(key, ts) dedup (Delete and empty Put("") shadowing)
    // - distinct timestamps on same user_key preserved in descending ts order
    // - mid-iteration tie-swap: idx=2 catches up to ("b", 10) where idx=1 is parked
    let i0 = Box::new(MockKeySliceIter::new(vec![]));
    let i1 = Box::new(MockKeySliceIter::new(vec![
        (b"a", 10, Value::Delete),
        (b"b", 10, put(b"from_1")),
        (b"c", 10, put(b"")),
    ]));
    let i2 = Box::new(MockKeySliceIter::new(vec![
        (b"a", 10, put(b"shadowed_2")),
        (b"a", 5, put(b"older_ts")),
        (b"a\x00", 10, put(b"prefix")),
        (b"b", 10, put(b"shadowed_mid_swap")),
        (b"c", 10, put(b"shadowed_by_empty")),
    ]));
    let i3 = Box::new(MockKeySliceIter::new(vec![
        (b"a", 10, put(b"shadowed_3")),
        (b"c", 10, Value::Delete),
        (b"d", 20, put(b"only_3")),
    ]));

    let mut merge = MergeIterator::create(vec![i0, i1, i2, i3]);
    assert_eq!(merge.num_active_iterators(), 3);

    assert_eq!(
        collect_key_slice(&mut merge),
        vec![
            (b"a".to_vec(), 10, Value::Delete),
            (b"a".to_vec(), 5, put(b"older_ts")),
            (b"a\x00".to_vec(), 10, put(b"prefix")),
            (b"b".to_vec(), 10, put(b"from_1")),
            (b"c".to_vec(), 10, put(b"")),
            (b"d".to_vec(), 20, put(b"only_3")),
        ]
    );

    assert!(!merge.is_valid());
    assert_eq!(merge.num_active_iterators(), 0);
    for _ in 0..3 {
        merge.next().unwrap();
        assert!(!merge.is_valid());
        assert_eq!(merge.num_active_iterators(), 0);
    }
}

#[test]
fn merge_error_propagation_without_peekmut_panic() {
    // Case 1: heap_top fails during dedup while another valid child sits in the heap
    // (heap len >= 2 forces BinaryHeap sift-down -> panics if PeekMut::pop was skipped).
    let mut merge = MergeIterator::create(vec![
        Box::new(MockKeySliceIter::new(vec![
            (b"a", 10, put(b"0a")),
            (b"d", 10, put(b"0d")),
        ])),
        Box::new(
            MockKeySliceIter::new(vec![(b"a", 10, put(b"1a")), (b"c", 10, put(b"1c"))])
                .with_fail_at(0, false),
        ),
        Box::new(MockKeySliceIter::new(vec![(b"b", 10, put(b"2b"))])),
    ]);
    assert!(matches!(merge.next(), Err(StorageError::Corruption(_))));
    assert!(!merge.is_valid());
    assert_eq!(merge.num_active_iterators(), 0);
    merge.next().unwrap();

    // Case 2: active `current` child fails on next().
    let mut merge = MergeIterator::create(vec![
        Box::new(
            MockKeySliceIter::new(vec![(b"a", 10, put(b"0a")), (b"c", 10, put(b"0c"))])
                .with_fail_at(0, false),
        ),
        Box::new(MockKeySliceIter::new(vec![(b"b", 10, put(b"1b"))])),
    ]);
    assert!(matches!(merge.next(), Err(StorageError::Corruption(_))));
    assert!(!merge.is_valid());
    assert_eq!(merge.num_active_iterators(), 0);
}

#[test]
fn two_merge_priority_empty_error_and_generic_gat() {
    // Empty combinations using KeyType<'a> = &'a [u8].
    let mut both_empty =
        TwoMergeIterator::create(MockSliceIter::new(vec![]), MockSliceIter::new(vec![])).unwrap();
    assert!(!both_empty.is_valid());
    both_empty.next().unwrap();

    let mut a_empty = TwoMergeIterator::create(
        MockSliceIter::new(vec![]),
        MockSliceIter::new(vec![(b"x", put(b"bx"))]),
    )
    .unwrap();
    assert_eq!(
        collect_slice(&mut a_empty),
        vec![(b"x".to_vec(), put(b"bx"))]
    );

    let mut b_empty = TwoMergeIterator::create(
        MockSliceIter::new(vec![(b"x", put(b"ax"))]),
        MockSliceIter::new(vec![]),
    )
    .unwrap();
    assert_eq!(
        collect_slice(&mut b_empty),
        vec![(b"x".to_vec(), put(b"ax"))]
    );

    // First-entry, middle, and last-entry ties (A always wins).
    let a = MockSliceIter::new(vec![
        (b"a", put(b"a1")),
        (b"c", Value::Delete),
        (b"e", put(b"")),
        (b"f", put(b"a_last")),
    ]);
    let b = MockSliceIter::new(vec![
        (b"a", put(b"b1")),
        (b"b", put(b"b2")),
        (b"c", put(b"b3")),
        (b"d", put(b"b4")),
        (b"f", put(b"b_last")),
    ]);
    let mut two = TwoMergeIterator::create(a, b).unwrap();
    assert_eq!(two.num_active_iterators(), 2);
    assert_eq!(
        collect_slice(&mut two),
        vec![
            (b"a".to_vec(), put(b"a1")),
            (b"b".to_vec(), put(b"b2")),
            (b"c".to_vec(), Value::Delete),
            (b"d".to_vec(), put(b"b4")),
            (b"e".to_vec(), put(b"")),
            (b"f".to_vec(), put(b"a_last")),
        ]
    );
    assert!(!two.is_valid());
    two.next().unwrap();

    // Error during initial tie-skip in create().
    let err_res = TwoMergeIterator::create(
        MockSliceIter::new(vec![(b"a", put(b"a1"))]),
        MockSliceIter::new(vec![(b"a", put(b"b1")), (b"b", put(b"b2"))]).with_fail_at(0),
    );
    assert!(matches!(err_res, Err(StorageError::Corruption(_))));
}

#[test]
fn fused_sticky_exhaustion_and_error_poisoning() {
    // Sticky exhaustion: must never re-poll inner once invalid.
    let inner = MockKeySliceIter::new(vec![(b"a", 10, put(b"v1"))]).panic_after_exhausted();
    let mut fused = FusedIterator::new(inner);
    assert_eq!(fused.key(), KeySlice::new(b"a", 10));
    fused.next().unwrap();
    assert!(!fused.is_valid());
    for _ in 0..3 {
        fused.next().unwrap();
        assert!(!fused.is_valid());
    }

    // Sticky error poisoning even when inner cursor stays valid on error:
    // - first next() preserves original Corruption error
    // - subsequent next() returns InvalidInput without re-polling inner
    // - key()/value() panic once poisoned
    let inner = MockKeySliceIter::new(vec![(b"a", 10, put(b"v1")), (b"b", 10, put(b"v2"))])
        .with_fail_at(0, true);
    let mut fused = FusedIterator::new(inner);
    assert!(fused.is_valid());
    assert!(matches!(fused.next(), Err(StorageError::Corruption(_))));
    assert!(!fused.is_valid());

    for _ in 0..2 {
        assert!(matches!(fused.next(), Err(StorageError::InvalidInput(_))));
    }
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = fused.key();
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = fused.value();
        }))
        .is_err()
    );
}

#[test]
fn end_to_end_layered_memtable_composition() {
    let m0 = MemTable::new(3);
    m0.put(KeySlice::new(b"k1", 30), ValueRef::Delete).unwrap();
    m0.put(KeySlice::new(b"k2", 20), ValueRef::Put(b""))
        .unwrap();

    let m1 = MemTable::new(2);
    m1.put(KeySlice::new(b"k1", 30), ValueRef::Put(b"stale"))
        .unwrap();
    m1.put(KeySlice::new(b"k1", 20), ValueRef::Put(b"k1_v20"))
        .unwrap();
    m1.put(KeySlice::new(b"k3", 10), ValueRef::Put(b"k3_m1"))
        .unwrap();

    let m2 = MemTable::new(1);
    m2.put(KeySlice::new(b"k2", 10), ValueRef::Put(b"k2_v10"))
        .unwrap();
    m2.put(KeySlice::new(b"k4", 5), ValueRef::Put(b"k4_v5"))
        .unwrap();

    let base = MemTable::new(0);
    base.put(KeySlice::new(b"k1", 20), ValueRef::Put(b"base_shadowed"))
        .unwrap();
    base.put(KeySlice::new(b"k1", 10), ValueRef::Put(b"k1_v10"))
        .unwrap();
    base.put(KeySlice::new(b"k3", 10), ValueRef::Put(b"base_k3"))
        .unwrap();
    base.put(KeySlice::new(b"k5", 1), ValueRef::Put(b"k5_v1_value"))
        .unwrap();

    let merge = MergeIterator::create(vec![
        Box::new(m0.scan(Bound::Unbounded, Bound::Unbounded)),
        Box::new(m1.scan(Bound::Unbounded, Bound::Unbounded)),
        Box::new(m2.scan(Bound::Unbounded, Bound::Unbounded)),
    ]);
    let mem = base.scan(Bound::Unbounded, Bound::Unbounded);
    let two = TwoMergeIterator::create(merge, mem).unwrap();
    let mut iter = FusedIterator::new(two);
    assert_eq!(iter.num_active_iterators(), 4);

    assert_eq!(
        collect_key_slice(&mut iter),
        vec![
            (b"k1".to_vec(), 30, Value::Delete),
            (b"k1".to_vec(), 20, put(b"k1_v20")),
            (b"k1".to_vec(), 10, put(b"k1_v10")),
            (b"k2".to_vec(), 20, put(b"")),
            (b"k2".to_vec(), 10, put(b"k2_v10")),
            (b"k3".to_vec(), 10, put(b"k3_m1")),
            (b"k4".to_vec(), 5, put(b"k4_v5")),
            (b"k5".to_vec(), 1, put(b"k5_v1_value")),
        ]
    );
    assert!(!iter.is_valid());
    // MergeIterator dropped to 0 active children; base leaf MemTableIterator stays 1.
    assert_eq!(iter.num_active_iterators(), 1);
}
