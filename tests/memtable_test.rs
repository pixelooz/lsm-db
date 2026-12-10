use std::ops::Bound;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use bytes::Bytes;

// Replace `mini_lsm` with your crate name from `Cargo.toml` if different.
use lsm_db::error::StorageError;
use lsm_db::iterator::StorageIterator;
use lsm_db::key::{
    KeyBytes, KeySlice, KeyVec, MAX_KEY_LEN, MAX_VAL_LEN, TS_MAX, TS_MIN, Value, ValueRef,
    map_user_bounds,
};
use lsm_db::memtable::{MemTable, MemTableIterator};

fn assert_storage_iterator<I: StorageIterator>(_iter: &I) {}

fn bound_as_slice(bound: &Bound<KeyBytes>) -> Bound<KeySlice<'_>> {
    match bound {
        Bound::Included(k) => Bound::Included(k.as_key_slice()),
        Bound::Excluded(k) => Bound::Excluded(k.as_key_slice()),
        Bound::Unbounded => Bound::Unbounded,
    }
}

fn collect_entries(iter: &mut MemTableIterator) -> Vec<(KeyBytes, Value)> {
    assert_storage_iterator(iter);
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((iter.key().to_key_bytes(), iter.value().to_owned()));
        iter.next().expect("memtable iterator next must succeed");
    }
    out
}

fn collect_keys(iter: &mut MemTableIterator) -> Vec<(Vec<u8>, u64)> {
    collect_entries(iter)
        .into_iter()
        .map(|(k, _)| (k.user_key().to_vec(), k.ts()))
        .collect()
}

#[test]
fn key_mvcc_ordering_and_prefix_separation() {
    let ordered_slices = [
        KeySlice::new(b"", TS_MAX),
        KeySlice::new(b"", 1),
        KeySlice::new(b"", TS_MIN),
        KeySlice::new(b"a", TS_MAX),
        KeySlice::new(b"a", 100),
        KeySlice::new(b"a", 1),
        KeySlice::new(b"a", TS_MIN),
        KeySlice::new(b"a\x00", TS_MAX),
        KeySlice::new(b"a\x00", 10),
        KeySlice::new(b"a\x00", TS_MIN),
        KeySlice::new(b"a\xff", TS_MAX),
        KeySlice::new(b"a\xff", TS_MIN),
        KeySlice::new(b"b", TS_MAX),
        KeySlice::new(b"b", TS_MIN),
    ];

    let ordered_vecs: Vec<KeyVec> = ordered_slices.iter().map(|k| k.to_key_vec()).collect();
    let ordered_bytes: Vec<KeyBytes> = ordered_slices.iter().map(|k| k.to_key_bytes()).collect();

    for i in 0..ordered_slices.len() {
        for j in 0..ordered_slices.len() {
            let expected = i.cmp(&j);
            assert_eq!(ordered_slices[i].cmp(&ordered_slices[j]), expected);
            assert_eq!(
                ordered_slices[i].partial_cmp(&ordered_slices[j]),
                Some(expected)
            );
            assert_eq!(ordered_slices[i] == ordered_slices[j], i == j);

            assert_eq!(ordered_vecs[i].cmp(&ordered_vecs[j]), expected);
            assert_eq!(ordered_vecs[i] == ordered_vecs[j], i == j);

            assert_eq!(ordered_bytes[i].cmp(&ordered_bytes[j]), expected);
            assert_eq!(ordered_bytes[i] == ordered_bytes[j], i == j);
        }
    }
}

#[test]
fn memtable_put_validation_boundaries_and_atomicity() {
    let mt = MemTable::new(1);

    // Empty user key must be rejected for both Put and Delete without mutating state.
    assert!(matches!(
        mt.put(KeySlice::new(b"", 1), ValueRef::Put(b"v")),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        mt.put(KeySlice::new(b"", 1), ValueRef::Delete),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(mt.is_empty());
    assert_eq!(mt.approximate_size(), 0);

    // Oversized key or value must be rejected without mutating state.
    let too_long_key = vec![b'k'; MAX_KEY_LEN + 1];
    let too_long_val = vec![b'v'; MAX_VAL_LEN + 1];
    assert!(matches!(
        mt.put(KeySlice::new(&too_long_key, 1), ValueRef::Put(b"v")),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        mt.put(KeySlice::new(&too_long_key, 1), ValueRef::Delete),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        mt.put(KeySlice::new(b"valid", 1), ValueRef::Put(&too_long_val)),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(mt.is_empty());
    assert_eq!(mt.approximate_size(), 0);

    // Exact MAX_KEY_LEN and MAX_VAL_LEN must succeed and round-trip.
    let max_key = vec![b'x'; MAX_KEY_LEN];
    let max_val = vec![b'y'; MAX_VAL_LEN];
    mt.put(KeySlice::new(&max_key, 10), ValueRef::Put(&max_val))
        .unwrap();

    let expected_after_put = MAX_KEY_LEN + std::mem::size_of::<u64>() + MAX_VAL_LEN;
    assert_eq!(mt.approximate_size(), expected_after_put);
    assert_eq!(
        mt.get(&max_key, 10),
        Some(Value::Put(Bytes::from(max_val.clone())))
    );

    // Max-length key with Delete must also succeed.
    mt.put(KeySlice::new(&max_key, 20), ValueRef::Delete)
        .unwrap();
    let expected_after_del = expected_after_put + MAX_KEY_LEN + std::mem::size_of::<u64>();
    assert_eq!(mt.approximate_size(), expected_after_del);
    assert_eq!(mt.get(&max_key, 20), Some(Value::Delete));

    // Rejections against a non-empty memtable must leave entries and size intact.
    assert!(matches!(
        mt.put(KeySlice::new(&too_long_key, 30), ValueRef::Put(b"z")),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        mt.put(KeySlice::new(&max_key, 30), ValueRef::Put(&too_long_val)),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        mt.put(KeySlice::new(b"", 30), ValueRef::Put(b"z")),
        Err(StorageError::InvalidInput(_))
    ));
    assert_eq!(mt.approximate_size(), expected_after_del);

    let scanned = collect_entries(&mut mt.scan(Bound::Unbounded, Bound::Unbounded));
    assert_eq!(scanned.len(), 2);
    assert_eq!(
        scanned[0],
        (
            KeyBytes::new(Bytes::from(max_key.clone()), 20),
            Value::Delete
        )
    );
    assert_eq!(
        scanned[1],
        (
            KeyBytes::new(Bytes::from(max_key), 10),
            Value::Put(Bytes::from(max_val))
        )
    );
}

#[test]
fn memtable_get_mvcc_history_tombstones_and_isolation() {
    let mt = MemTable::new(2);

    // Empty key lookup on empty memtable must return None without panicking.
    assert_eq!(mt.get(b"", TS_MIN), None);
    assert_eq!(mt.get(b"", TS_MAX), None);

    // Neighboring keys on both sides (including binary prefix neighbor).
    mt.put(KeySlice::new(b"j", 50), ValueRef::Put(b"j50"))
        .unwrap();
    mt.put(KeySlice::new(b"k\x00", 5), ValueRef::Put(b"k_nul_5"))
        .unwrap();
    mt.put(KeySlice::new(b"l", 5), ValueRef::Put(b"l5"))
        .unwrap();

    // Multi-version lifecycle on "k": Put -> empty Put("") -> Delete -> resurrected Put.
    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"v1"))
        .unwrap();
    mt.put(KeySlice::new(b"k", 20), ValueRef::Put(b"")).unwrap();
    mt.put(KeySlice::new(b"k", 30), ValueRef::Delete).unwrap();
    mt.put(KeySlice::new(b"k", 40), ValueRef::Put(b"v2"))
        .unwrap();

    // Empty key lookup on non-empty memtable must still return None.
    assert_eq!(mt.get(b"", 100), None);

    // Before first version of "k": must NOT bleed into "k\x00" or "l".
    assert_eq!(mt.get(b"k", TS_MIN), None);
    assert_eq!(mt.get(b"k", 9), None);

    // At/between versions.
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"v1")))
    );
    assert_eq!(
        mt.get(b"k", 15),
        Some(Value::Put(Bytes::from_static(b"v1")))
    );
    assert_eq!(
        mt.get(b"k", 19),
        Some(Value::Put(Bytes::from_static(b"v1")))
    );

    assert_eq!(mt.get(b"k", 20), Some(Value::Put(Bytes::new())));
    assert_eq!(mt.get(b"k", 25), Some(Value::Put(Bytes::new())));
    assert_eq!(mt.get(b"k", 29), Some(Value::Put(Bytes::new())));

    assert_eq!(mt.get(b"k", 30), Some(Value::Delete));
    assert_eq!(mt.get(b"k", 35), Some(Value::Delete));
    assert_eq!(mt.get(b"k", 39), Some(Value::Delete));

    assert_eq!(
        mt.get(b"k", 40),
        Some(Value::Put(Bytes::from_static(b"v2")))
    );
    assert_eq!(
        mt.get(b"k", TS_MAX),
        Some(Value::Put(Bytes::from_static(b"v2")))
    );

    // Older than all versions of "j" must not bleed into "k".
    assert_eq!(mt.get(b"j", 49), None);
    assert_eq!(
        mt.get(b"j", 50),
        Some(Value::Put(Bytes::from_static(b"j50")))
    );

    // Missing key between existing keys.
    assert_eq!(mt.get(b"k_missing", TS_MAX), None);

    // Extreme timestamp boundaries TS_MIN and TS_MAX.
    mt.put(KeySlice::new(b"edge", TS_MIN), ValueRef::Put(b"min"))
        .unwrap();
    mt.put(KeySlice::new(b"edge", TS_MAX), ValueRef::Put(b"max"))
        .unwrap();
    assert_eq!(
        mt.get(b"edge", TS_MIN),
        Some(Value::Put(Bytes::from_static(b"min")))
    );
    assert_eq!(
        mt.get(b"edge", 1),
        Some(Value::Put(Bytes::from_static(b"min")))
    );
    assert_eq!(
        mt.get(b"edge", TS_MAX - 1),
        Some(Value::Put(Bytes::from_static(b"min")))
    );
    assert_eq!(
        mt.get(b"edge", TS_MAX),
        Some(Value::Put(Bytes::from_static(b"max")))
    );
}

#[test]
fn memtable_put_same_key_ts_overwrite() {
    let mt = MemTable::new(3);

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"old"))
        .unwrap();
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"old")))
    );
    let size1 = mt.approximate_size();

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"new_value"))
        .unwrap();
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"new_value")))
    );
    let size2 = mt.approximate_size();
    assert!(size2 > size1);

    mt.put(KeySlice::new(b"k", 10), ValueRef::Delete).unwrap();
    assert_eq!(mt.get(b"k", 10), Some(Value::Delete));

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"")).unwrap();
    assert_eq!(mt.get(b"k", 10), Some(Value::Put(Bytes::new())));

    // Overwrites must replace in place; scan must yield a single entry.
    let entries = collect_entries(&mut mt.scan(Bound::Unbounded, Bound::Unbounded));
    assert_eq!(
        entries,
        vec![(
            KeyBytes::new(Bytes::from_static(b"k"), 10),
            Value::Put(Bytes::new())
        )]
    );
}

#[test]
fn memtable_scan_with_map_user_bounds_end_to_end() {
    let mt = MemTable::new(5);

    for (k, ts) in [
        (b"a".as_slice(), TS_MAX),
        (b"a", 20),
        (b"a", 10),
        (b"a", TS_MIN),
        (b"a\x00", TS_MAX),
        (b"b", 20),
        (b"b", 10),
        (b"b", 5),
        (b"c", TS_MAX),
        (b"c", 10),
        (b"c", TS_MIN),
    ] {
        mt.put(KeySlice::new(k, ts), ValueRef::Put(k)).unwrap();
    }

    let scan_user = |lower: Bound<&[u8]>, upper: Bound<&[u8]>, read_ts: u64| {
        let (l, u) = map_user_bounds(lower, upper, read_ts);
        collect_keys(&mut mt.scan(bound_as_slice(&l), bound_as_slice(&u)))
    };

    // Included("a")..Included("b") at read_ts=10:
    // skips invisible versions of "a" (> 10), includes all versions of strictly greater keys up to "b".
    assert_eq!(
        scan_user(Bound::Included(b"a"), Bound::Included(b"b"), 10),
        vec![
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
            (b"a\x00".to_vec(), TS_MAX),
            (b"b".to_vec(), 20),
            (b"b".to_vec(), 10),
            (b"b".to_vec(), 5),
        ]
    );

    // Excluded("a")..Excluded("c") must exclude ALL versions of "a" (down to TS_MIN)
    // and ALL versions of "c" (up to TS_MAX).
    assert_eq!(
        scan_user(Bound::Excluded(b"a"), Bound::Excluded(b"c"), 10),
        vec![
            (b"a\x00".to_vec(), TS_MAX),
            (b"b".to_vec(), 20),
            (b"b".to_vec(), 10),
            (b"b".to_vec(), 5),
        ]
    );

    // Point user range Included("b")..Included("b") at read_ts=10 and read_ts=4.
    assert_eq!(
        scan_user(Bound::Included(b"b"), Bound::Included(b"b"), 10),
        vec![(b"b".to_vec(), 10), (b"b".to_vec(), 5)]
    );
    assert_eq!(
        scan_user(Bound::Included(b"b"), Bound::Included(b"b"), 4),
        vec![]
    );

    // Empty / inverted translated bounds must return empty without panicking.
    assert_eq!(
        scan_user(Bound::Included(b"b"), Bound::Excluded(b"b"), 10),
        vec![]
    );
    assert_eq!(
        scan_user(Bound::Excluded(b"b"), Bound::Included(b"b"), 10),
        vec![]
    );
    assert_eq!(
        scan_user(Bound::Included(b"c"), Bound::Included(b"a"), 10),
        vec![]
    );

    // Unbounded combinations.
    assert_eq!(
        scan_user(Bound::Unbounded, Bound::Excluded(b"a\x00"), 10),
        vec![
            (b"a".to_vec(), TS_MAX),
            (b"a".to_vec(), 20),
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
        ]
    );
    assert_eq!(
        scan_user(Bound::Excluded(b"b"), Bound::Unbounded, 10),
        vec![
            (b"c".to_vec(), TS_MAX),
            (b"c".to_vec(), 10),
            (b"c".to_vec(), TS_MIN),
        ]
    );

    // Extreme read_ts values on single key.
    assert_eq!(
        scan_user(Bound::Included(b"a"), Bound::Included(b"a"), TS_MAX),
        vec![
            (b"a".to_vec(), TS_MAX),
            (b"a".to_vec(), 20),
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
        ]
    );
    assert_eq!(
        scan_user(Bound::Included(b"a"), Bound::Included(b"a"), TS_MIN),
        vec![(b"a".to_vec(), TS_MIN)]
    );
}

#[test]
fn memtable_scan_empty_inverted_bounds_and_exhausted_next() {
    // Empty memtable scans.
    let empty_mt = MemTable::new(6);
    for (l, u) in [
        (Bound::Unbounded, Bound::Unbounded),
        (
            Bound::Included(KeySlice::new(b"a", 10)),
            Bound::Included(KeySlice::new(b"z", 0)),
        ),
        (
            Bound::Included(KeySlice::new(b"z", 10)),
            Bound::Included(KeySlice::new(b"a", 10)),
        ),
    ] {
        let mut iter = empty_mt.scan(l, u);
        assert!(!iter.is_valid());
        assert_eq!(iter.num_active_iterators(), 1);
        for _ in 0..3 {
            iter.next().expect("next on invalid iterator must be no-op");
            assert!(!iter.is_valid());
        }
    }

    // Non-empty memtable with hostile inverted/empty/out-of-range bounds.
    let mt = MemTable::new(7);
    mt.put(KeySlice::new(b"a", 10), ValueRef::Put(b"va"))
        .unwrap();
    mt.put(KeySlice::new(b"b", 20), ValueRef::Put(b"vb20"))
        .unwrap();
    mt.put(KeySlice::new(b"b", 10), ValueRef::Put(b"vb10"))
        .unwrap();
    mt.put(KeySlice::new(b"c", 10), ValueRef::Put(b"vc"))
        .unwrap();

    let empty_cases = [
        // Inverted user keys.
        (
            Bound::Included(KeySlice::new(b"c", 10)),
            Bound::Included(KeySlice::new(b"a", 10)),
        ),
        // Same internal key with non-overlapping endpoints.
        (
            Bound::Included(KeySlice::new(b"a", 10)),
            Bound::Excluded(KeySlice::new(b"a", 10)),
        ),
        (
            Bound::Excluded(KeySlice::new(b"a", 10)),
            Bound::Included(KeySlice::new(b"a", 10)),
        ),
        (
            Bound::Excluded(KeySlice::new(b"a", 10)),
            Bound::Excluded(KeySlice::new(b"a", 10)),
        ),
        // Same user key, inverted timestamps: ("b", 10) > ("b", 20).
        (
            Bound::Included(KeySlice::new(b"b", 10)),
            Bound::Included(KeySlice::new(b"b", 20)),
        ),
        // Translated Included("b")..Excluded("b") at read_ts=10.
        (
            Bound::Included(KeySlice::new(b"b", 10)),
            Bound::Excluded(KeySlice::new(b"b", TS_MAX)),
        ),
        // Entirely before / after / in gap between entries.
        (Bound::Unbounded, Bound::Excluded(KeySlice::new(b"a", 10))),
        (Bound::Excluded(KeySlice::new(b"c", 10)), Bound::Unbounded),
        (
            Bound::Excluded(KeySlice::new(b"a", 10)),
            Bound::Excluded(KeySlice::new(b"b", 20)),
        ),
    ];

    for (l, u) in empty_cases {
        let mut iter = mt.scan(l, u);
        assert!(!iter.is_valid(), "expected empty iterator for {l:?}..{u:?}");
        for _ in 0..3 {
            iter.next().unwrap();
            assert!(!iter.is_valid());
        }
    }

    // Repeated next() after exhausting a valid iterator.
    let mut iter = mt.scan(
        Bound::Included(KeySlice::new(b"a", 10)),
        Bound::Included(KeySlice::new(b"a", 10)),
    );
    assert!(iter.is_valid());
    assert_eq!(iter.key(), KeySlice::new(b"a", 10));
    assert_eq!(iter.value(), ValueRef::Put(b"va"));

    iter.next().unwrap();
    assert!(!iter.is_valid());
    for _ in 0..5 {
        iter.next().unwrap();
        assert!(!iter.is_valid());
    }
}

#[test]
fn memtable_iterator_outlives_memtable_drop() {
    let mut iter = {
        let mt = MemTable::new(8);
        mt.put(KeySlice::new(b"k1", 10), ValueRef::Put(b"v1"))
            .unwrap();
        mt.put(KeySlice::new(b"k2", 20), ValueRef::Delete).unwrap();
        mt.scan(Bound::Unbounded, Bound::Unbounded)
    }; // MemTable dropped here; iterator's owned Arc<SkipMap> keeps entries alive.

    assert_eq!(
        collect_entries(&mut iter),
        vec![
            (
                KeyBytes::new(Bytes::from_static(b"k1"), 10),
                Value::Put(Bytes::from_static(b"v1"))
            ),
            (KeyBytes::new(Bytes::from_static(b"k2"), 20), Value::Delete),
        ]
    );
}

#[test]
fn memtable_concurrent_writes_and_monotonic_scans() {
    const WRITER_THREADS: usize = 4;
    const SCANNER_THREADS: usize = 4;
    const KEYS_PER_WRITER: usize = 250;

    let mt = Arc::new(MemTable::new(99));
    let done = Arc::new(AtomicBool::new(false));
    let start_barrier = Arc::new(Barrier::new(WRITER_THREADS + SCANNER_THREADS));

    let mut writers = Vec::with_capacity(WRITER_THREADS);
    for tid in 0..WRITER_THREADS {
        let mt = Arc::clone(&mt);
        let barrier = Arc::clone(&start_barrier);
        writers.push(thread::spawn(move || {
            barrier.wait();
            let mut local_bytes = 0usize;
            for i in 0..KEYS_PER_WRITER {
                // Interleave timestamps on shared user keys to maximize skiplist contention.
                let user_key = format!("k_{i:04}");
                let ts = ((i * WRITER_THREADS + tid) as u64) + 1;
                let value_bytes = format!("val_{tid}_{i}");
                let val_ref = match (tid + i) % 3 {
                    0 => ValueRef::Put(value_bytes.as_bytes()),
                    1 => ValueRef::Put(b""),
                    _ => ValueRef::Delete,
                };
                local_bytes += user_key.len()
                    + std::mem::size_of::<u64>()
                    + val_ref.as_bytes().map_or(0, <[u8]>::len);
                mt.put(KeySlice::new(user_key.as_bytes(), ts), val_ref)
                    .expect("concurrent put must succeed");
            }
            local_bytes
        }));
    }

    let mut scanners = Vec::with_capacity(SCANNER_THREADS);
    for sid in 0..SCANNER_THREADS {
        let mt = Arc::clone(&mt);
        let done = Arc::clone(&done);
        let barrier = Arc::clone(&start_barrier);
        scanners.push(thread::spawn(move || {
            barrier.wait();
            let mut scans = 0usize;
            while !done.load(Ordering::Acquire) || scans < 3 {
                let bounded = (sid + scans).is_multiple_of(2);
                let mut iter = if bounded {
                    mt.scan(
                        Bound::Included(KeySlice::new(b"k_0050", TS_MAX)),
                        Bound::Excluded(KeySlice::new(b"k_0200", TS_MAX)),
                    )
                } else {
                    mt.scan(Bound::Unbounded, Bound::Unbounded)
                };

                let mut prev: Option<KeyBytes> = None;
                while iter.is_valid() {
                    let curr = iter.key().to_key_bytes();
                    if let Some(prev_key) = &prev {
                        assert!(
                            curr > *prev_key,
                            "scan must yield strictly ascending internal keys: prev={prev_key:?}, curr={curr:?}"
                        );
                    }
                    if bounded {
                        assert!(curr.user_key() >= b"k_0050".as_slice());
                        assert!(curr.user_key() < b"k_0200".as_slice());
                    }
                    let _ = iter.value();
                    prev = Some(curr);
                    iter.next().expect("scan next must succeed");
                }
                iter.next().expect("exhausted next must be a no-op");
                assert!(!iter.is_valid());
                scans += 1;
            }
        }));
    }

    let mut expected_bytes = 0usize;
    for w in writers {
        expected_bytes += w.join().expect("writer thread panicked");
    }
    done.store(true, Ordering::Release);
    for s in scanners {
        s.join().expect("scanner thread panicked");
    }

    assert_eq!(mt.approximate_size(), expected_bytes);

    let mut expected_entries = Vec::with_capacity(WRITER_THREADS * KEYS_PER_WRITER);
    for tid in 0..WRITER_THREADS {
        for i in 0..KEYS_PER_WRITER {
            let user_key = format!("k_{i:04}");
            let ts = ((i * WRITER_THREADS + tid) as u64) + 1;
            let expected_val = match (tid + i) % 3 {
                0 => Value::Put(Bytes::from(format!("val_{tid}_{i}"))),
                1 => Value::Put(Bytes::new()),
                _ => Value::Delete,
            };
            assert_eq!(mt.get(user_key.as_bytes(), ts), Some(expected_val.clone()));
            expected_entries.push((KeyBytes::new(Bytes::from(user_key), ts), expected_val));
        }
    }
    expected_entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));

    let scanned = collect_entries(&mut mt.scan(Bound::Unbounded, Bound::Unbounded));
    assert_eq!(scanned, expected_entries);
}
