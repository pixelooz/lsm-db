use std::sync::Arc;

use bytes::Bytes;

use lsm_db::block::{Block, BlockBuilder, BlockIterator};
use lsm_db::error::StorageError;
use lsm_db::key::{KeySlice, MAX_KEY_LEN, MAX_VAL_LEN, TS_MAX, TS_MIN, Value, ValueRef};

fn collect_block(iter: &mut BlockIterator) -> Vec<(Vec<u8>, u64, Value)> {
    let mut out = Vec::new();
    while iter.is_valid() {
        out.push((
            iter.key().raw_bytes_ref().to_vec(),
            iter.key().ts(),
            iter.value().to_owned(),
        ));
        iter.next();
    }
    out
}

fn sample_search_block() -> Arc<Block> {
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
    let encoded = builder.build().unwrap().encode();
    Arc::new(Block::decode(&encoded).unwrap())
}

// Reference 2-entry block (39 bytes):
//   [0..15]  ("ab", 10) Delete      -> overlap=0, rest=2, "ab", ts, kind=0
//   [15..33] ("ac", 5)  Put("xy")   -> overlap=1, rest=1, "c", ts, kind=1, val_len=2, "xy"
//   [33..37] offsets [0, 15]
//   [37..39] entry_count = 2
fn sample_encoded_block() -> Vec<u8> {
    let mut builder = BlockBuilder::new(4096);
    assert!(
        builder
            .add(KeySlice::new(b"ab", 10), ValueRef::Delete)
            .unwrap()
    );
    assert!(
        builder
            .add(KeySlice::new(b"ac", 5), ValueRef::Put(b"xy"))
            .unwrap()
    );
    let encoded = builder.build().unwrap().encode().to_vec();
    assert_eq!(encoded.len(), 39);
    encoded
}

#[test]
fn encode_decode_roundtrip_with_prefix_compression() {
    let mut builder = BlockBuilder::new(4096);
    assert!(
        builder
            .add(KeySlice::new(b"user_key_1", 100), ValueRef::Put(b"val1"))
            .unwrap()
    );
    assert!(
        builder
            .add(KeySlice::new(b"user_key_1", 50), ValueRef::Delete)
            .unwrap()
    );
    assert!(
        builder
            .add(KeySlice::new(b"user_key_1", 1), ValueRef::Put(b""))
            .unwrap()
    );
    assert!(
        builder
            .add(KeySlice::new(b"user_key_20", 10), ValueRef::Put(b"v20"))
            .unwrap()
    );

    assert_eq!(builder.first_key(), Some(KeySlice::new(b"user_key_1", 100)));
    assert_eq!(builder.last_key(), Some(KeySlice::new(b"user_key_20", 10)));

    // Data bytes: 29 + 13 + 15 + 20 = 77; offsets: 4 * 2 = 8; count: 2 => 87.
    let estimated = builder.estimated_size();
    assert_eq!(estimated, 87);

    let encoded = builder.build().unwrap().encode();
    assert_eq!(encoded.len(), estimated);

    // Same user_key versions compress to rest_len = 0; "user_key_20" shares 9 bytes.
    assert_eq!(&encoded[29..33], &[0, 10, 0, 0]);
    assert_eq!(&encoded[42..46], &[0, 10, 0, 0]);
    assert_eq!(&encoded[57..61], &[0, 9, 0, 2]);

    let decoded = Arc::new(Block::decode(&encoded).unwrap());
    assert_eq!(decoded.num_entries(), 4);
    assert_eq!(decoded.encode(), encoded);

    let mut iter = BlockIterator::create_and_seek_to_first(decoded);
    assert_eq!(
        collect_block(&mut iter),
        [
            (
                b"user_key_1".to_vec(),
                100,
                Value::Put(Bytes::from_static(b"val1"))
            ),
            (b"user_key_1".to_vec(), 50, Value::Delete),
            (b"user_key_1".to_vec(), 1, Value::Put(Bytes::new())),
            (
                b"user_key_20".to_vec(),
                10,
                Value::Put(Bytes::from_static(b"v20"))
            ),
        ]
    );
}

#[test]
fn builder_rejects_empty_build_and_invalid_keys() {
    assert!(matches!(
        BlockBuilder::new(4096).build(),
        Err(StorageError::InvalidInput(_))
    ));

    let mut builder = BlockBuilder::new(4096);
    let oversized_key = vec![b'k'; MAX_KEY_LEN + 1];
    let oversized_val = vec![b'v'; MAX_VAL_LEN + 1];

    for (k, v) in [
        (b"".as_slice(), ValueRef::Put(b"v")),
        (b"", ValueRef::Delete),
        (oversized_key.as_slice(), ValueRef::Put(b"v")),
        (b"ok", ValueRef::Put(&oversized_val)),
    ] {
        assert!(matches!(
            builder.add(KeySlice::new(k, 10), v),
            Err(StorageError::InvalidInput(_))
        ));
    }
    assert!(builder.is_empty());

    assert!(
        builder
            .add(KeySlice::new(b"b", 10), ValueRef::Put(b"v"))
            .unwrap()
    );
    let size_before = builder.estimated_size();

    // Duplicate (k, ts), higher ts on same user key (sorts earlier in MVCC), and smaller key.
    for (k, ts) in [(b"b".as_slice(), 10), (b"b", 20), (b"a", 5)] {
        assert!(matches!(
            builder.add(KeySlice::new(k, ts), ValueRef::Put(b"bad")),
            Err(StorageError::InvalidInput(_))
        ));
    }

    assert_eq!(builder.estimated_size(), size_before);
    let block = Arc::new(builder.build().unwrap());
    let mut iter = BlockIterator::create_and_seek_to_first(block);
    assert_eq!(
        collect_block(&mut iter),
        [(b"b".to_vec(), 10, Value::Put(Bytes::from_static(b"v")))]
    );
}

#[test]
fn builder_accepts_first_oversized_entry_and_guards_u16_offset() {
    let mut tiny = BlockBuilder::new(0);
    assert!(
        tiny.add(KeySlice::new(b"a", 10), ValueRef::Put(b"hello"))
            .unwrap()
    );
    assert!(
        !tiny
            .add(KeySlice::new(b"b", 10), ValueRef::Put(b"world"))
            .unwrap()
    );
    assert_eq!(tiny.build().unwrap().num_entries(), 1);

    // Huge block_size ensures the second add is rejected specifically by u16 offset overflow.
    let max_key = vec![b'a'; MAX_KEY_LEN];
    let max_val = vec![b'v'; MAX_VAL_LEN];
    let mut huge = BlockBuilder::new(256 * 1024);

    assert!(
        huge.add(KeySlice::new(&max_key, 42), ValueRef::Put(&max_val))
            .unwrap()
    );
    assert!(
        !huge
            .add(KeySlice::new(b"z", 1), ValueRef::Put(b"next"))
            .unwrap()
    );

    let expected_len = 15 + MAX_KEY_LEN + MAX_VAL_LEN + 4;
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
fn iterator_seek_to_key_handles_mvcc_and_boundaries() {
    let block = sample_search_block();
    #[allow(clippy::type_complexity)]
    let probes: [(&[u8], u64, Option<(&[u8], u64, Value)>); 11] = [
        (
            b"0",
            1,
            Some((b"a", TS_MAX, Value::Put(Bytes::from_static(b"a_max")))),
        ),
        (
            b"a",
            TS_MAX,
            Some((b"a", TS_MAX, Value::Put(Bytes::from_static(b"a_max")))),
        ),
        (b"a", 50, Some((b"a", 10, Value::Delete))),
        (b"a", 5, Some((b"a", TS_MIN, Value::Put(Bytes::new())))),
        (
            b"a\x00",
            1,
            Some((b"b", 20, Value::Put(Bytes::from_static(b"b20")))),
        ),
        (
            b"b",
            15,
            Some((b"b", 10, Value::Put(Bytes::from_static(b"b10")))),
        ),
        (
            b"b",
            9,
            Some((b"d", 5, Value::Put(Bytes::from_static(b"d5")))),
        ),
        (
            b"c",
            100,
            Some((b"d", 5, Value::Put(Bytes::from_static(b"d5")))),
        ),
        (
            b"d",
            5,
            Some((b"d", 5, Value::Put(Bytes::from_static(b"d5")))),
        ),
        (b"d", 4, None),
        (b"e", TS_MAX, None),
    ];

    for (target_k, target_ts, expected) in probes {
        let iter = BlockIterator::create_and_seek_to_key(
            Arc::clone(&block),
            KeySlice::new(target_k, target_ts),
        );
        match expected {
            Some((ek, ets, ev)) => {
                assert!(iter.is_valid());
                assert_eq!(iter.key(), KeySlice::new(ek, ets));
                assert_eq!(iter.value(), ev.as_ref());
            }
            None => assert!(!iter.is_valid()),
        }
    }
}

#[test]
fn iterator_reseek_recovers_after_exhaustion() {
    let block = sample_search_block();
    let mut iter = BlockIterator::create_and_seek_to_key(block, KeySlice::new(b"z", 1));

    assert!(!iter.is_valid());
    iter.next();
    iter.next();
    assert!(!iter.is_valid());

    iter.seek_to_index(0);
    assert!(iter.is_valid());
    assert_eq!(iter.key(), KeySlice::new(b"a", TS_MAX));

    iter.seek_to_key(KeySlice::new(b"b", 15));
    assert_eq!(
        collect_block(&mut iter),
        [
            (b"b".to_vec(), 10, Value::Put(Bytes::from_static(b"b10"))),
            (b"d".to_vec(), 5, Value::Put(Bytes::from_static(b"d5"))),
        ]
    );
}

#[test]
fn decode_rejects_bad_footer_and_offsets() {
    let valid = sample_encoded_block();

    let mut nonzero_first_offset = valid.clone();
    nonzero_first_offset[34] = 1;

    let mut duplicate_offset = valid.clone();
    duplicate_offset[36] = 0;

    let mut oob_offset = valid.clone();
    oob_offset[36] = 33;

    let mut short_entry_span = valid.clone();
    short_entry_span[36] = 10;

    for raw in [
        vec![],
        vec![0x00],
        vec![0x00, 0x00],             // entry_count == 0
        vec![0x00, 0x00, 0xFF, 0xFF], // offsets section exceeds buffer
        vec![0x00, 0x00, 0x00, 0x01], // data_end == 0
        nonzero_first_offset,
        duplicate_offset,
        oob_offset,
        short_entry_span,
    ] {
        assert!(matches!(
            Block::decode(&raw),
            Err(StorageError::Corruption(_))
        ));
    }
}

#[test]
fn decode_rejects_corrupt_entry_framing() {
    let valid = sample_encoded_block();

    let mut entry0_overlap = valid.clone();
    entry0_overlap[1] = 1;

    let mut overlap_past_first_key = valid.clone();
    overlap_past_first_key[16] = 3;

    let mut bad_kind = valid.clone();
    bad_kind[14] = 0x02;

    let mut val_len_short = valid.clone();
    val_len_short[30] = 1;

    let mut val_len_long = valid.clone();
    val_len_long[30] = 3;

    let mut trailing_after_delete = valid.clone();
    trailing_after_delete.insert(15, 0xAA);
    trailing_after_delete[37] = 16;

    let mut empty_first_key = vec![0, 0, 0, 0];
    empty_first_key.extend_from_slice(&1u64.to_be_bytes());
    empty_first_key.push(0);
    empty_first_key.extend_from_slice(&0u16.to_be_bytes());
    empty_first_key.extend_from_slice(&1u16.to_be_bytes());

    let mut empty_second_key = valid[..15].to_vec();
    empty_second_key.extend_from_slice(&[0, 0, 0, 0]);
    empty_second_key.extend_from_slice(&1u64.to_be_bytes());
    empty_second_key.push(0);
    empty_second_key.extend_from_slice(&0u16.to_be_bytes());
    empty_second_key.extend_from_slice(&15u16.to_be_bytes());
    empty_second_key.extend_from_slice(&2u16.to_be_bytes());

    let mut put_missing_val_len = valid[..15].to_vec();
    put_missing_val_len.extend_from_slice(&[0, 1, 0, 1, b'c']);
    put_missing_val_len.extend_from_slice(&5u64.to_be_bytes());
    put_missing_val_len.push(1);
    put_missing_val_len.extend_from_slice(&0u16.to_be_bytes());
    put_missing_val_len.extend_from_slice(&15u16.to_be_bytes());
    put_missing_val_len.extend_from_slice(&2u16.to_be_bytes());

    for raw in [
        entry0_overlap,
        empty_first_key,
        overlap_past_first_key,
        empty_second_key,
        bad_kind,
        trailing_after_delete,
        val_len_short,
        val_len_long,
        put_missing_val_len,
    ] {
        assert!(matches!(
            Block::decode(&raw),
            Err(StorageError::Corruption(_))
        ));
    }
}
