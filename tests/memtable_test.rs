use std::ops::Bound;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use bytes::Bytes;

use lsm_db::error::StorageError;
use lsm_db::iterator::StorageIterator;
use lsm_db::key::{
    KeyBytes, KeySlice, KeyVec, MAX_KEY_LEN, MAX_VAL_LEN, TS_MAX, TS_MIN, Value, ValueRef,
    map_user_bounds,
};
use lsm_db::memtable::{MemTable, MemTableIterator};

fn collect_entries(mut iter: MemTableIterator) -> Vec<(KeyBytes, Value)> {
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((iter.key().to_key_bytes(), iter.value().to_owned()));
        iter.next().expect("memtable scan next should succeed");
    }
    out
}

fn scan_user_range(
    mt: &MemTable,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    read_ts: u64,
) -> Vec<(Vec<u8>, u64)> {
    let (lower, upper) = map_user_bounds(lower, upper, read_ts);
    let iter = mt.scan(
        lower.as_ref().map(KeyBytes::as_key_slice),
        upper.as_ref().map(KeyBytes::as_key_slice),
    );

    collect_entries(iter)
        .into_iter()
        .map(|(k, _)| (k.raw_bytes_ref().to_vec(), k.ts()))
        .collect()
}

// --- Type & Key Invariants ---

#[test]
fn type_contracts_hold_at_compile_time() {
    fn assert_error<T: std::error::Error + Send + Sync + 'static>() {}
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_static<T: 'static>() {}

    assert_error::<StorageError>();
    assert_send_sync::<MemTable>();
    assert_static::<MemTableIterator>();
    assert_eq!(
        std::mem::size_of::<ValueRef<'_>>(),
        std::mem::size_of::<&[u8]>()
    );
}

#[test]
fn key_orders_user_key_asc_and_ts_desc_without_prefix_collision() {
    let slices = [
        KeySlice::new(b"", TS_MAX),
        KeySlice::new(b"", TS_MIN),
        KeySlice::new(b"a", TS_MAX),
        KeySlice::new(b"a", 10),
        KeySlice::new(b"a", TS_MIN),
        KeySlice::new(b"a\x00", TS_MAX),
        KeySlice::new(b"a\x00", TS_MIN),
        KeySlice::new(b"a\xff", TS_MAX),
        KeySlice::new(b"b", TS_MAX),
    ];
    let vecs: Vec<KeyVec> = slices.iter().map(|k| k.to_key_vec()).collect();
    let bytes: Vec<KeyBytes> = slices.iter().map(|k| k.to_key_bytes()).collect();

    for i in 0..slices.len() {
        for j in 0..slices.len() {
            let expected = i.cmp(&j);
            assert_eq!(slices[i].cmp(&slices[j]), expected);
            assert_eq!(slices[i] == slices[j], i == j);
            assert_eq!(vecs[i].cmp(&vecs[j]), expected);
            assert_eq!(bytes[i].cmp(&bytes[j]), expected);
        }
    }
}

// --- Write Validation & Size Limits ---

#[test]
fn put_rejects_empty_and_oversized_inputs_without_mutating_state() {
    let mt = MemTable::new(1);
    let oversized_key = vec![b'k'; MAX_KEY_LEN + 1];
    let oversized_val = vec![b'v'; MAX_VAL_LEN + 1];

    let invalid_cases = [
        (b"".as_slice(), ValueRef::Put(b"v")),
        (b"", ValueRef::Delete),
        (oversized_key.as_slice(), ValueRef::Put(b"v")),
        (oversized_key.as_slice(), ValueRef::Delete),
        (b"ok", ValueRef::Put(&oversized_val)),
    ];

    for (key, val) in invalid_cases {
        assert!(matches!(
            mt.put(KeySlice::new(key, 1), val),
            Err(StorageError::InvalidInput(_))
        ));
    }
    assert!(mt.is_empty());
    assert_eq!(mt.approximate_size(), 0);

    // Rejections against a populated memtable must leave entries and size intact.
    mt.put(KeySlice::new(b"seed", 1), ValueRef::Put(b"ok"))
        .unwrap();
    let size_before = mt.approximate_size();

    for (key, val) in invalid_cases {
        assert!(matches!(
            mt.put(KeySlice::new(key, 2), val),
            Err(StorageError::InvalidInput(_))
        ));
    }
    assert_eq!(mt.approximate_size(), size_before);
    assert_eq!(
        mt.get(b"seed", 2),
        Some(Value::Put(Bytes::from_static(b"ok")))
    );
}

#[test]
fn put_and_get_support_exact_max_key_and_value_lengths() {
    let mt = MemTable::new(2);
    let max_key = vec![b'x'; MAX_KEY_LEN];
    let max_val = vec![b'y'; MAX_VAL_LEN];
    let ts_bytes = std::mem::size_of::<u64>();

    mt.put(KeySlice::new(&max_key, 10), ValueRef::Put(&max_val))
        .unwrap();
    mt.put(KeySlice::new(&max_key, 20), ValueRef::Delete)
        .unwrap();

    let expected_size = (MAX_KEY_LEN + ts_bytes + MAX_VAL_LEN) + (MAX_KEY_LEN + ts_bytes);
    assert_eq!(mt.approximate_size(), expected_size);
    assert_eq!(
        mt.get(&max_key, 10),
        Some(Value::Put(Bytes::from(max_val.clone())))
    );
    assert_eq!(mt.get(&max_key, 20), Some(Value::Delete));
    assert_eq!(mt.get(&vec![b'x'; MAX_KEY_LEN + 1], 20), None);

    assert_eq!(
        collect_entries(mt.scan(Bound::Unbounded, Bound::Unbounded)),
        vec![
            (
                KeyBytes::new(Bytes::from(max_key.clone()), 20),
                Value::Delete
            ),
            (
                KeyBytes::new(Bytes::from(max_key), 10),
                Value::Put(Bytes::from(max_val))
            ),
        ]
    );
}

// --- MVCC Point Lookups ---

#[test]
fn get_resolves_mvcc_history_empty_values_and_tombstones() {
    let mt = MemTable::new(3);

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"v1"))
        .unwrap();
    mt.put(KeySlice::new(b"k", 20), ValueRef::Put(b"")).unwrap();
    mt.put(KeySlice::new(b"k", 30), ValueRef::Delete).unwrap();
    mt.put(KeySlice::new(b"k", 40), ValueRef::Put(b"v2"))
        .unwrap();

    // Before first version.
    assert_eq!(mt.get(b"k", TS_MIN), None);
    assert_eq!(mt.get(b"k", 9), None);

    // On and between every version.
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"v1")))
    );
    assert_eq!(
        mt.get(b"k", 19),
        Some(Value::Put(Bytes::from_static(b"v1")))
    );
    assert_eq!(mt.get(b"k", 20), Some(Value::Put(Bytes::new())));
    assert_eq!(mt.get(b"k", 29), Some(Value::Put(Bytes::new())));
    assert_eq!(mt.get(b"k", 30), Some(Value::Delete));
    assert_eq!(mt.get(b"k", 39), Some(Value::Delete));
    assert_eq!(
        mt.get(b"k", 40),
        Some(Value::Put(Bytes::from_static(b"v2")))
    );
    assert_eq!(
        mt.get(b"k", TS_MAX),
        Some(Value::Put(Bytes::from_static(b"v2")))
    );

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
        mt.get(b"edge", TS_MAX - 1),
        Some(Value::Put(Bytes::from_static(b"min")))
    );
    assert_eq!(
        mt.get(b"edge", TS_MAX),
        Some(Value::Put(Bytes::from_static(b"max")))
    );
}

#[test]
fn get_isolates_neighboring_keys_and_returns_none_for_empty_key() {
    let mt = MemTable::new(4);
    assert_eq!(mt.get(b"", TS_MAX), None);

    mt.put(KeySlice::new(b"j", 50), ValueRef::Put(b"j50"))
        .unwrap();
    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"k10"))
        .unwrap();
    mt.put(KeySlice::new(b"k\x00", 5), ValueRef::Put(b"k_nul"))
        .unwrap();
    mt.put(KeySlice::new(b"l", 5), ValueRef::Put(b"l5"))
        .unwrap();

    // Timestamps older than a key's earliest version must not bleed into the next key.
    assert_eq!(mt.get(b"j", 49), None);
    assert_eq!(mt.get(b"k", 9), None);
    assert_eq!(mt.get(b"missing", TS_MAX), None);
    assert_eq!(mt.get(b"", TS_MAX), None);
}

#[test]
fn put_overwrites_identical_key_and_timestamp_in_place() {
    let mt = MemTable::new(5);

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"old"))
        .unwrap();
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"old")))
    );

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"new"))
        .unwrap();
    assert_eq!(
        mt.get(b"k", 10),
        Some(Value::Put(Bytes::from_static(b"new")))
    );

    mt.put(KeySlice::new(b"k", 10), ValueRef::Delete).unwrap();
    assert_eq!(mt.get(b"k", 10), Some(Value::Delete));

    mt.put(KeySlice::new(b"k", 10), ValueRef::Put(b"")).unwrap();
    assert_eq!(mt.get(b"k", 10), Some(Value::Put(Bytes::new())));

    assert_eq!(
        collect_entries(mt.scan(Bound::Unbounded, Bound::Unbounded)),
        vec![(
            KeyBytes::new(Bytes::from_static(b"k"), 10),
            Value::Put(Bytes::new())
        )]
    );
}

// --- Scanning, Bound Translation & Iterator Ownership ---

#[test]
fn scan_respects_translated_user_bounds_and_timestamps() {
    let mt = MemTable::new(6);
    for (k, ts) in [
        (b"a".as_slice(), TS_MAX),
        (b"a", 20),
        (b"a", 10),
        (b"a", TS_MIN),
        (b"a\x00", TS_MAX),
        (b"b", 20),
        (b"b", 10),
        (b"c", TS_MAX),
        (b"c", TS_MIN),
    ] {
        mt.put(KeySlice::new(k, ts), ValueRef::Put(k)).unwrap();
    }
    // Lower Included("a") skips ts > read_ts for "a"; strictly greater keys keep all versions.
    assert_eq!(
        scan_user_range(&mt, Bound::Included(b"a"), Bound::Included(b"b"), 10),
        [
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
            (b"a\x00".to_vec(), TS_MAX),
            (b"b".to_vec(), 20),
            (b"b".to_vec(), 10),
        ]
    );
    // Excluded("a") drops all versions down to TS_MIN; Excluded("c") drops all up to TS_MAX.
    assert_eq!(
        scan_user_range(&mt, Bound::Excluded(b"a"), Bound::Excluded(b"c"), 10),
        [
            (b"a\x00".to_vec(), TS_MAX),
            (b"b".to_vec(), 20),
            (b"b".to_vec(), 10),
        ]
    );
    // Unbounded ends.
    assert_eq!(
        scan_user_range(&mt, Bound::Unbounded, Bound::Excluded(b"a\x00"), 10),
        [
            (b"a".to_vec(), TS_MAX),
            (b"a".to_vec(), 20),
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
        ]
    );
    assert_eq!(
        scan_user_range(&mt, Bound::Excluded(b"b"), Bound::Unbounded, 10),
        [(b"c".to_vec(), TS_MAX), (b"c".to_vec(), TS_MIN)]
    );

    // Single-key bounds across read_ts boundaries.
    assert_eq!(
        scan_user_range(&mt, Bound::Included(b"b"), Bound::Included(b"b"), 10),
        [(b"b".to_vec(), 10)]
    );
    assert!(scan_user_range(&mt, Bound::Included(b"b"), Bound::Included(b"b"), 9).is_empty());
    assert_eq!(
        scan_user_range(&mt, Bound::Included(b"a"), Bound::Included(b"a"), TS_MAX),
        [
            (b"a".to_vec(), TS_MAX),
            (b"a".to_vec(), 20),
            (b"a".to_vec(), 10),
            (b"a".to_vec(), TS_MIN),
        ]
    );
    assert_eq!(
        scan_user_range(&mt, Bound::Included(b"a"), Bound::Included(b"a"), TS_MIN),
        [(b"a".to_vec(), TS_MIN)]
    );
}

#[test]
fn scan_handles_empty_and_inverted_bounds_and_post_exhaustion_next() {
    // Empty memtable.
    let empty_mt = MemTable::new(7);
    let mut iter = empty_mt.scan(Bound::Unbounded, Bound::Unbounded);
    assert!(!iter.is_valid());
    iter.next().unwrap();
    assert!(!iter.is_valid());

    // Populated memtable with hostile inverted/empty user and internal bounds.
    let mt = MemTable::new(8);
    mt.put(KeySlice::new(b"a", 10), ValueRef::Put(b"va"))
        .unwrap();
    mt.put(KeySlice::new(b"b", 20), ValueRef::Put(b"vb20"))
        .unwrap();
    mt.put(KeySlice::new(b"b", 10), ValueRef::Put(b"vb10"))
        .unwrap();
    mt.put(KeySlice::new(b"c", 10), ValueRef::Put(b"vc"))
        .unwrap();

    assert!(scan_user_range(&mt, Bound::Included(b"b"), Bound::Excluded(b"b"), 10).is_empty());
    assert!(scan_user_range(&mt, Bound::Excluded(b"b"), Bound::Included(b"b"), 10).is_empty());
    assert!(scan_user_range(&mt, Bound::Included(b"c"), Bound::Included(b"a"), 10).is_empty());

    let inverted_internal = [
        (
            Bound::Included(KeySlice::new(b"c", 10)),
            Bound::Included(KeySlice::new(b"a", 10)),
        ),
        (
            Bound::Included(KeySlice::new(b"b", 10)),
            Bound::Included(KeySlice::new(b"b", 20)),
        ),
        (
            Bound::Included(KeySlice::new(b"a", 10)),
            Bound::Excluded(KeySlice::new(b"a", 10)),
        ),
        (
            Bound::Excluded(KeySlice::new(b"a", 10)),
            Bound::Excluded(KeySlice::new(b"b", 20)),
        ),
    ];
    for (lower, upper) in inverted_internal {
        let mut iter = mt.scan(lower, upper);
        assert!(!iter.is_valid());
        iter.next().unwrap();
        assert!(!iter.is_valid());
    }

    // Repeated next() after exhausting a valid iterator must remain a safe no-op.
    let mut single = mt.scan(
        Bound::Included(KeySlice::new(b"a", 10)),
        Bound::Included(KeySlice::new(b"a", 10)),
    );
    assert!(single.is_valid());
    single.next().unwrap();
    for _ in 0..3 {
        assert!(!single.is_valid());
        single.next().unwrap();
    }
}

#[test]
fn iterator_outlives_dropped_memtable() {
    let iter = {
        let mt = MemTable::new(9);
        mt.put(KeySlice::new(b"k1", 10), ValueRef::Put(b"v1"))
            .unwrap();
        mt.put(KeySlice::new(b"k2", 20), ValueRef::Delete).unwrap();
        mt.scan(Bound::Unbounded, Bound::Unbounded)
    };

    assert_eq!(
        collect_entries(iter),
        vec![
            (
                KeyBytes::new(Bytes::from_static(b"k1"), 10),
                Value::Put(Bytes::from_static(b"v1"))
            ),
            (KeyBytes::new(Bytes::from_static(b"k2"), 20), Value::Delete),
        ]
    );
}

// --- Concurrency ---

#[test]
fn concurrent_writes_and_scans_preserve_order_and_durability() {
    const WRITERS: usize = 4;
    const SCANNERS: usize = 4;
    const KEYS_PER_WRITER: usize = 250;

    let mt = Arc::new(MemTable::new(99));
    let done = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(WRITERS + SCANNERS));

    // Writers interleave unique timestamps on shared user keys to maximize skiplist contention.
    let writer_handles: Vec<_> = (0..WRITERS)
        .map(|tid| {
            let (mt, barrier) = (Arc::clone(&mt), Arc::clone(&barrier));
            thread::spawn(move || {
                barrier.wait();
                let mut written_bytes = 0usize;
                for i in 0..KEYS_PER_WRITER {
                    let key = format!("k_{i:04}");
                    let ts = ((i * WRITERS + tid) as u64) + 1;
                    let payload = format!("v_{tid}_{i}");
                    let val = match (tid + i) % 3 {
                        0 => ValueRef::Put(payload.as_bytes()),
                        1 => ValueRef::Put(b""),
                        _ => ValueRef::Delete,
                    };
                    written_bytes += key.len()
                        + std::mem::size_of::<u64>()
                        + val.as_bytes().map_or(0, <[u8]>::len);
                    mt.put(KeySlice::new(key.as_bytes(), ts), val).unwrap();
                }
                written_bytes
            })
        })
        .collect();

    // Scanners continuously check strict key monotonicity during live concurrent writes.
    let scanner_handles: Vec<_> = (0..SCANNERS)
        .map(|sid| {
            let (mt, done, barrier) = (Arc::clone(&mt), Arc::clone(&done), Arc::clone(&barrier));
            thread::spawn(move || {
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
                        if let Some(p) = &prev {
                            assert!(curr > *p, "keys must stay strictly ascending");
                        }
                        if bounded {
                            assert!(
                                curr.raw_bytes_ref() >= b"k_0050".as_slice()
                                    && curr.raw_bytes_ref() < b"k_0200".as_slice()
                            );
                        }
                        let _ = iter.value();
                        prev = Some(curr);
                        iter.next().unwrap();
                    }
                    scans += 1;
                }
            })
        })
        .collect();

    let expected_bytes: usize = writer_handles
        .into_iter()
        .map(|h| h.join().expect("writer panicked"))
        .sum();
    done.store(true, Ordering::Release);
    for h in scanner_handles {
        h.join().expect("scanner panicked");
    }

    assert_eq!(mt.approximate_size(), expected_bytes);

    let mut expected = Vec::with_capacity(WRITERS * KEYS_PER_WRITER);
    for tid in 0..WRITERS {
        for i in 0..KEYS_PER_WRITER {
            let key = format!("k_{i:04}");
            let ts = ((i * WRITERS + tid) as u64) + 1;
            let val = match (tid + i) % 3 {
                0 => Value::Put(Bytes::from(format!("v_{tid}_{i}"))),
                1 => Value::Put(Bytes::new()),
                _ => Value::Delete,
            };
            assert_eq!(mt.get(key.as_bytes(), ts), Some(val.clone()));
            expected.push((KeyBytes::new(Bytes::from(key), ts), val));
        }
    }
    expected.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));

    assert_eq!(
        collect_entries(mt.scan(Bound::Unbounded, Bound::Unbounded)),
        expected
    );
}
