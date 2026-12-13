use std::sync::Arc;

use bytes::Bytes;

use lsm_db::block::{Block, BlockBuilder, BlockIterator};
use lsm_db::error::StorageError;
use lsm_db::key::{KeySlice, MAX_KEY_LEN, MAX_VAL_LEN, TS_MAX, TS_MIN, Value, ValueRef};

fn put(s: &'static [u8]) -> Value {
    Value::Put(Bytes::from_static(s))
}

fn collect_block(iter: &mut BlockIterator) -> Vec<(Vec<u8>, u64, Value)> {
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((
            iter.key().user_key().to_vec(),
            iter.key().ts(),
            iter.value().to_owned(),
        ));
        iter.next();
    }
    out
}

#[test]
fn block_encode_decode_prefix_compression_and_tombstones() {
    let mut builder = BlockBuilder::new(4096);
    assert!(builder.is_empty());
    assert_eq!(builder.first_key(), None);
    assert_eq!(builder.last_key(), None);

    let entries = [
        (b"user_key_1".as_slice(), 100u64, ValueRef::Put(b"val1")),
        (b"user_key_1", 50, ValueRef::Delete),
        (b"user_key_1", 1, ValueRef::Put(b"")),
        (b"user_key_20", 10, ValueRef::Put(b"v20")),
    ];
    for (k, ts, v) in entries {
        assert!(builder.add(KeySlice::new(k, ts), v).unwrap());
    }

    assert!(!builder.is_empty());
    assert_eq!(builder.first_key(), Some(KeySlice::new(b"user_key_1", 100)));
    assert_eq!(builder.last_key(), Some(KeySlice::new(b"user_key_20", 10)));

    // Exact encoded sizes:
    // entry 0: 15 + 10 + 4 = 29 (offset 0)
    // entry 1: 13 + 0      = 13 (offset 29, overlap=10, rest_len=0)
    // entry 2: 15 + 0 + 0  = 15 (offset 42, overlap=10, rest_len=0)
    // entry 3: 15 + 2 + 3  = 20 (offset 57, overlap=9,  rest_len=2)
    // data=77, offsets=4*2=8, count=2 => total=87 bytes.
    let estimated = builder.estimated_size();
    assert_eq!(estimated, 87);

    let block = builder.build().unwrap();
    assert_eq!(block.num_entries(), 4);

    let encoded = block.encode();
    assert_eq!(encoded.len(), estimated);

    // Verify prefix compression headers directly on the wire bytes.
    assert_eq!(&encoded[29..33], &[0, 10, 0, 0]); // entry 1: overlap=10, rest_len=0
    assert_eq!(&encoded[42..46], &[0, 10, 0, 0]); // entry 2: overlap=10, rest_len=0
    assert_eq!(&encoded[57..61], &[0, 9, 0, 2]); // entry 3: overlap=9, rest_len=2

    let decoded = Arc::new(Block::decode(&encoded).unwrap());
    assert_eq!(decoded.num_entries(), 4);
    assert_eq!(decoded.encode(), encoded);

    let mut iter = BlockIterator::create_and_seek_to_first(decoded);
    assert_eq!(
        collect_block(&mut iter),
        vec![
            (b"user_key_1".to_vec(), 100, put(b"val1")),
            (b"user_key_1".to_vec(), 50, Value::Delete),
            (b"user_key_1".to_vec(), 1, put(b"")),
            (b"user_key_20".to_vec(), 10, put(b"v20")),
        ]
    );
}

#[test]
fn block_builder_validation_and_ordering_atomicity() {
    // Empty block cannot be built.
    assert!(matches!(
        BlockBuilder::new(4096).build(),
        Err(StorageError::InvalidInput(_))
    ));

    let mut builder = BlockBuilder::new(4096);
    let too_long_key = vec![b'k'; MAX_KEY_LEN + 1];
    let too_long_val = vec![b'v'; MAX_VAL_LEN + 1];

    // Invalid inputs on an empty builder must not mutate state.
    for (k, v) in [
        (b"".as_slice(), ValueRef::Put(b"v")),
        (b"", ValueRef::Delete),
        (too_long_key.as_slice(), ValueRef::Put(b"v")),
        (b"ok", ValueRef::Put(&too_long_val)),
    ] {
        assert!(matches!(
            builder.add(KeySlice::new(k, 10), v),
            Err(StorageError::InvalidInput(_))
        ));
        assert!(builder.is_empty());
    }

    assert!(
        builder
            .add(KeySlice::new(b"b", 10), ValueRef::Put(b"v"))
            .unwrap()
    );
    let size_before = builder.estimated_size();

    // Duplicate key, larger ts on same user_key (sorts earlier in MVCC), smaller user_key,
    // empty key, and oversized inputs must all return InvalidInput without mutating state.
    for (k, ts, v) in [
        (b"b".as_slice(), 10u64, ValueRef::Put(b"dup")),
        (b"b", 20, ValueRef::Put(b"older_in_order")),
        (b"a", 5, ValueRef::Put(b"smaller")),
        (b"", 1, ValueRef::Put(b"empty")),
        (too_long_key.as_slice(), 1, ValueRef::Put(b"big_k")),
        (b"c", 1, ValueRef::Put(&too_long_val)),
    ] {
        assert!(matches!(
            builder.add(KeySlice::new(k, ts), v),
            Err(StorageError::InvalidInput(_))
        ));
    }

    assert_eq!(builder.estimated_size(), size_before);
    assert_eq!(builder.first_key(), Some(KeySlice::new(b"b", 10)));
    assert_eq!(builder.last_key(), Some(KeySlice::new(b"b", 10)));
    let block = Arc::new(builder.build().unwrap());
    assert_eq!(
        collect_block(&mut BlockIterator::create_and_seek_to_first(block)),
        vec![(b"b".to_vec(), 10, put(b"v"))]
    );
}

#[test]
fn block_builder_capacity_and_max_len_entry_no_u16_overflow() {
    // block_size = 0 still accepts the first valid entry, then refuses the second.
    let mut tiny = BlockBuilder::new(0);
    assert!(
        tiny.add(KeySlice::new(b"a", 10), ValueRef::Put(b"hello"))
            .unwrap()
    );
    let size_after_first = tiny.estimated_size();
    assert!(
        !tiny
            .add(KeySlice::new(b"b", 10), ValueRef::Put(b"world"))
            .unwrap()
    );
    assert_eq!(tiny.estimated_size(), size_after_first);
    assert_eq!(tiny.build().unwrap().num_entries(), 1);

    // Exact MAX_KEY_LEN + MAX_VAL_LEN entry succeeds on an empty block; even with a huge
    // block_size, the second entry must return Ok(false) because data.len() > u16::MAX.
    let max_key = vec![b'a'; MAX_KEY_LEN];
    let max_val = vec![b'v'; MAX_VAL_LEN];
    let mut huge = BlockBuilder::new(256 * 1024);
    assert!(
        huge.add(KeySlice::new(&max_key, 42), ValueRef::Put(&max_val))
            .unwrap()
    );
    assert!(
        !huge
            .add(KeySlice::new(b"z", 1), ValueRef::Put(b"overflow_offset"))
            .unwrap()
    );
    assert_eq!(huge.first_key(), Some(KeySlice::new(&max_key, 42)));
    assert_eq!(huge.last_key(), Some(KeySlice::new(&max_key, 42)));

    let expected_len = 15 + MAX_KEY_LEN + MAX_VAL_LEN + 2 + 2;
    assert_eq!(huge.estimated_size(), expected_len);

    let encoded = huge.build().unwrap().encode();
    assert_eq!(encoded.len(), expected_len);
    let decoded = Arc::new(Block::decode(&encoded).unwrap());

    let mut iter = BlockIterator::create_and_seek_to_first(decoded);
    assert!(iter.is_valid());
    assert_eq!(iter.key(), KeySlice::new(&max_key, 42));
    assert_eq!(iter.value(), ValueRef::Put(&max_val));
    iter.next();
    assert!(!iter.is_valid());
}

#[test]
fn block_iterator_mvcc_binary_search_and_reseek() {
    let mut builder = BlockBuilder::new(4096);
    for (k, ts, v) in [
        (b"a".as_slice(), TS_MAX, ValueRef::Put(b"a_max")),
        (b"a", 10, ValueRef::Delete),
        (b"a", TS_MIN, ValueRef::Put(b"")),
        (b"a\x00", 50, ValueRef::Put(b"a_nul")),
        (b"b", 20, ValueRef::Put(b"b20")),
        (b"b", 10, ValueRef::Put(b"b10")),
        (b"d", 5, ValueRef::Put(b"d5")),
    ] {
        assert!(builder.add(KeySlice::new(k, ts), v).unwrap());
    }
    let block = Arc::new(Block::decode(&builder.build().unwrap().encode()).unwrap());

    #[allow(clippy::type_complexity)]
    let probes: [(&[u8], u64, Option<(&[u8], u64, Value)>); 13] = [
        (b"0", 1, Some((b"a", TS_MAX, put(b"a_max")))),
        (b"a", TS_MAX, Some((b"a", TS_MAX, put(b"a_max")))),
        (b"a", 50, Some((b"a", 10, Value::Delete))),
        (b"a", 10, Some((b"a", 10, Value::Delete))),
        (b"a", 5, Some((b"a", TS_MIN, put(b"")))),
        (b"a", TS_MIN, Some((b"a", TS_MIN, put(b"")))),
        (b"a\x00", 1, Some((b"b", 20, put(b"b20")))),
        (b"b", 15, Some((b"b", 10, put(b"b10")))),
        (b"b", 9, Some((b"d", 5, put(b"d5")))),
        (b"c", 100, Some((b"d", 5, put(b"d5")))),
        (b"d", 5, Some((b"d", 5, put(b"d5")))),
        (b"d", 4, None),
        (b"e", TS_MAX, None),
    ];

    let mut reused = BlockIterator::create_and_seek_to_first(Arc::clone(&block));
    for (target_k, target_ts, expected) in probes {
        let target = KeySlice::new(target_k, target_ts);
        let fresh = BlockIterator::create_and_seek_to_key(Arc::clone(&block), target);
        reused.seek_to_key(target);

        for iter in [&fresh, &reused] {
            match &expected {
                Some((ek, ets, ev)) => {
                    assert!(
                        iter.is_valid(),
                        "expected valid for probe ({target_k:?}, {target_ts})"
                    );
                    assert_eq!(iter.key(), KeySlice::new(ek, *ets));
                    assert_eq!(iter.value(), ev.as_ref());
                }
                None => assert!(
                    !iter.is_valid(),
                    "expected invalid for probe ({target_k:?}, {target_ts})"
                ),
            }
        }
    }

    // Exhausted next() must be a safe no-op, and re-seeking must recover cleanly.
    assert!(!reused.is_valid());
    for _ in 0..3 {
        reused.next();
        assert!(!reused.is_valid());
    }
    reused.seek_to_index(0);
    assert!(reused.is_valid());
    assert_eq!(reused.key(), KeySlice::new(b"a", TS_MAX));

    reused.seek_to_key(KeySlice::new(b"b", 15));
    assert_eq!(
        collect_block(&mut reused),
        vec![
            (b"b".to_vec(), 10, put(b"b10")),
            (b"d".to_vec(), 5, put(b"d5")),
        ]
    );
}

#[test]
fn block_decode_hostile_corruption_matrix() {
    // Valid 2-entry reference block:
    // entry 0 [0..15]:  ("ab", 10) Delete -> overlap=0, rest=2, "ab", ts=10, kind=0
    // entry 1 [15..33]: ("ac", 5)  Put("xy") -> overlap=1, rest=1, "c", ts=5, kind=1, val_len=2, "xy"
    // offsets [33..37]: [0, 15], count [37..39]: 2. Total = 39 bytes.
    let mut b = BlockBuilder::new(4096);
    assert!(b.add(KeySlice::new(b"ab", 10), ValueRef::Delete).unwrap());
    assert!(
        b.add(KeySlice::new(b"ac", 5), ValueRef::Put(b"xy"))
            .unwrap()
    );
    let valid = b.build().unwrap().encode().to_vec();
    assert_eq!(valid.len(), 39);

    let mutate = |idx: usize, val: u8| {
        let mut buf = valid.clone();
        buf[idx] = val;
        buf
    };

    let mut trailing_after_delete = valid.clone();
    trailing_after_delete.insert(15, 0xAA);
    trailing_after_delete[37] = 16; // shift offsets[1] from 15 to 16

    let mut entry0_empty_key = vec![0, 0, 0, 0];
    entry0_empty_key.extend_from_slice(&1u64.to_be_bytes());
    entry0_empty_key.push(0); // Delete
    entry0_empty_key.extend_from_slice(&0u16.to_be_bytes());
    entry0_empty_key.extend_from_slice(&1u16.to_be_bytes());

    let mut entry1_empty_full_key = valid[..15].to_vec();
    entry1_empty_full_key.extend_from_slice(&[0, 0, 0, 0]);
    entry1_empty_full_key.extend_from_slice(&1u64.to_be_bytes());
    entry1_empty_full_key.push(0); // Delete
    entry1_empty_full_key.extend_from_slice(&0u16.to_be_bytes());
    entry1_empty_full_key.extend_from_slice(&15u16.to_be_bytes());
    entry1_empty_full_key.extend_from_slice(&2u16.to_be_bytes());

    let mut put_missing_val_len = valid[..15].to_vec();
    put_missing_val_len.extend_from_slice(&[0, 1, 0, 1, b'c']);
    put_missing_val_len.extend_from_slice(&5u64.to_be_bytes());
    put_missing_val_len.push(1); // Put with 0 remaining bytes for val_len
    put_missing_val_len.extend_from_slice(&0u16.to_be_bytes());
    put_missing_val_len.extend_from_slice(&15u16.to_be_bytes());
    put_missing_val_len.extend_from_slice(&2u16.to_be_bytes());

    let cases: [(&str, Vec<u8>); 18] = [
        ("empty", vec![]),
        ("one_byte", vec![0x00]),
        ("zero_entries", vec![0x00, 0x00]),
        ("huge_entry_count", vec![0x00, 0x00, 0xFF, 0xFF]),
        ("zero_data_end", vec![0x00, 0x00, 0x00, 0x01]),
        ("offsets_0_nonzero", mutate(34, 1)),
        ("offsets_not_monotonic", mutate(36, 0)),
        ("offset_out_of_bounds", mutate(36, 33)),
        ("truncated_entry", mutate(36, 10)),
        ("entry0_nonzero_overlap", mutate(1, 1)),
        ("entry0_empty_key", entry0_empty_key),
        ("overlap_exceeds_first_key", mutate(16, 3)),
        ("entry1_empty_full_key", entry1_empty_full_key),
        ("unknown_kind_0x02", mutate(14, 0x02)),
        ("unknown_kind_0xff", mutate(28, 0xFF)),
        ("trailing_byte_after_delete", trailing_after_delete),
        ("val_len_too_short", mutate(30, 1)),
        ("val_len_too_long", mutate(30, 3)),
    ];

    for (label, bytes) in cases {
        assert!(
            matches!(Block::decode(&bytes), Err(StorageError::Corruption(_))),
            "corruption case `{label}` must return Corruption"
        );
    }
    assert!(matches!(
        Block::decode(&put_missing_val_len),
        Err(StorageError::Corruption(_))
    ));
}
