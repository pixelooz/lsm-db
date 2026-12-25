use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tempfile::TempDir;

use lsm_db::error::StorageError;
use lsm_db::iterator::{SstConcatIterator, StorageIterator};
use lsm_db::key::{KeySlice, ValueRef};
use lsm_db::sst::{
    BlockCache, BlockMeta, Bloom, FileObject, MAGIC_NUMBER, SST_FOOTER_SIZE, SsTable,
    SsTableBuilder, SsTableIterator, VERSION_NUMBER,
};

type OwnedEntry = (Vec<u8>, u64, Option<Vec<u8>>);

fn entry(key: &[u8], ts: u64, val: Option<&[u8]>) -> OwnedEntry {
    (key.to_vec(), ts, val.map(ToOwned::to_owned))
}

fn collect_iter<I>(iter: &mut I) -> Vec<OwnedEntry>
where
    I: for<'a> StorageIterator<KeyType<'a> = KeySlice<'a>>,
{
    let mut out = Vec::new();
    while iter.is_valid() {
        let val = match iter.value() {
            ValueRef::Put(v) => Some(v.to_vec()),
            ValueRef::Delete => None,
        };
        out.push((iter.key().bytes_ref().to_vec(), iter.key().ts(), val));
        iter.next().expect("iterator next failed");
    }
    out
}

#[allow(clippy::type_complexity)]
fn build_sst(
    dir: &Path,
    id: usize,
    block_size: usize,
    cache: Option<Arc<BlockCache>>,
    entries: &[(&[u8], u64, Option<&[u8]>)],
) -> (PathBuf, Arc<SsTable>) {
    let mut builder = SsTableBuilder::new(block_size);
    for &(k, ts, val) in entries {
        let v = val.map_or(ValueRef::Delete, ValueRef::Put);
        builder.add(KeySlice::new(k, ts), v).expect("add failed");
    }
    let path = dir.join(format!("{id:05}.sst"));
    let sst = builder.build(&path, id, cache).expect("build failed");
    (path, Arc::new(sst))
}

/// Overwrites the 36-byte SST footer with a freshly computed CRC32.
fn rewrite_footer(
    file_bytes: &mut [u8],
    meta_offset: u64,
    bloom_offset: u64,
    max_ts: u64,
    version: u32,
    magic: u32,
) {
    let start = file_bytes.len() - usize::from(SST_FOOTER_SIZE);
    let footer = &mut file_bytes[start..];
    footer[0..8].copy_from_slice(&meta_offset.to_be_bytes());
    footer[8..16].copy_from_slice(&bloom_offset.to_be_bytes());
    footer[16..24].copy_from_slice(&max_ts.to_be_bytes());
    footer[24..28].copy_from_slice(&version.to_be_bytes());
    footer[28..32].copy_from_slice(&magic.to_be_bytes());
    let crc = crc32fast::hash(&footer[0..32]);
    footer[32..36].copy_from_slice(&crc.to_be_bytes());
}

fn assert_open_corrupt(dir: &Path, name: &str, bytes: &[u8]) {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    let file = FileObject::open(&path).unwrap();
    let res = SsTable::open(99, None, file);
    assert!(
        matches!(res, Err(StorageError::Corruption(_))),
        "expected Corruption for {name}, got: {res:?}"
    );
}

// ---------------------------------------------------------------------------
// Bloom Filter
// ---------------------------------------------------------------------------

#[test]
fn bloom_accuracy_and_bits_per_key() {
    assert_eq!(Bloom::bloom_bits_per_key(0.01), 10);
    assert!(Bloom::bloom_bits_per_key(0.01) >= 1);
    assert!(Bloom::bloom_bits_per_key(0.0) >= 1);
    assert!(Bloom::bloom_bits_per_key(1.0) >= 1);
    assert!(Bloom::bloom_bits_per_key(f64::NAN) >= 1);

    let present: Vec<Vec<u8>> = (0..1_000)
        .map(|i| format!("key_{i:05}").into_bytes())
        .collect();
    let hashes: Vec<u32> = present.iter().map(|k| farmhash::fingerprint32(k)).collect();

    let bloom = Bloom::build_from_key_hashes(&hashes, Bloom::bloom_bits_per_key(0.01));
    let mut encoded = Vec::new();
    bloom.encode(&mut encoded);
    let decoded = Bloom::decode(&encoded).unwrap();

    // 0% false negatives on all inserted keys.
    for key in &present {
        assert!(decoded.may_contain_key(key), "false negative for {key:?}");
    }

    // False positive rate on 10,000 absent keys must stay well below 3%.
    let absent_count = 10_000;
    let false_positives = (0..absent_count)
        .filter(|i| decoded.may_contain_key(format!("absent_{i:06}").as_bytes()))
        .count();
    let fpr = false_positives as f64 / absent_count as f64;
    assert!(fpr < 0.03, "Bloom FPR too high: {fpr:.4}");
}

#[test]
fn bloom_decode_rejects_corrupt_inputs() {
    // Shorter than minimum 6 bytes (1B filter + 1B k + 4B CRC).
    assert!(matches!(
        Bloom::decode(&[0u8; 5]),
        Err(StorageError::Corruption(_))
    ));

    let bloom = Bloom::build_from_key_hashes(&[farmhash::fingerprint32(b"hello")], 10);
    let mut valid = Vec::new();
    bloom.encode(&mut valid);

    // Flipped payload byte -> CRC mismatch.
    let mut bad_crc = valid.clone();
    bad_crc[0] ^= 0xFF;
    assert!(matches!(
        Bloom::decode(&bad_crc),
        Err(StorageError::Corruption(_))
    ));

    // Valid CRC but out-of-range k (0 and 31).
    for bad_k in [0u8, 31u8] {
        let mut buf = vec![0xAA; 8];
        buf.push(bad_k);
        let crc = crc32fast::hash(&buf);
        buf.extend_from_slice(&crc.to_be_bytes());
        assert!(
            matches!(Bloom::decode(&buf), Err(StorageError::Corruption(_))),
            "expected Corruption for k={bad_k}"
        );
    }
}

// ---------------------------------------------------------------------------
// SsTable Build, Round-Trip & Seeking
// ---------------------------------------------------------------------------

#[test]
fn sstable_builder_rejects_empty_and_unsorted() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("00001.sst");
    let tmp_path = dir.path().join("00001.sst.tmp");

    let empty = SsTableBuilder::new(4096);
    assert!(empty.is_empty());
    assert!(matches!(
        empty.build(&path, 1, None),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(!path.exists());
    assert!(!tmp_path.exists());

    // Force one entry per block (block_size = 1) to catch violations across block boundaries.
    let mut builder = SsTableBuilder::new(1);
    builder
        .add(KeySlice::new(b"k2", 10), ValueRef::Put(b"v"))
        .unwrap();
    builder
        .add(KeySlice::new(b"k2", 5), ValueRef::Put(b"v"))
        .unwrap();

    // Duplicate (user_key, ts), older-before-newer ts (MVCC sorts ts descending), and smaller user_key.
    assert!(matches!(
        builder.add(KeySlice::new(b"k2", 5), ValueRef::Put(b"v")),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        builder.add(KeySlice::new(b"k2", 8), ValueRef::Put(b"v")),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        builder.add(KeySlice::new(b"k1", 100), ValueRef::Put(b"v")),
        Err(StorageError::InvalidInput(_))
    ));
}

#[test]
fn sstable_roundtrip_mvcc_and_atomic_tmp_cleanup() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("00005.sst");
    let expected_tmp = dir.path().join("00005.sst.tmp");

    #[allow(clippy::type_complexity)]
    let input: Vec<(&[u8], u64, Option<&[u8]>)> = vec![
        (b"alpha", 20, Some(b"v20")),
        (b"alpha", 10, Some(b"")),    // live empty value != tombstone
        (b"alpha", 5, None),          // explicit tombstone
        (b"beta", 42, Some(b"peak")), // highest ts in table
        (b"gamma", 1, Some(b"tail")),
    ];

    let mut builder = SsTableBuilder::new(64);
    for &(k, ts, val) in &input {
        let v = val.map_or(ValueRef::Delete, ValueRef::Put);
        builder.add(KeySlice::new(k, ts), v).unwrap();
    }
    assert!(!builder.is_empty());
    assert!(builder.estimated_size() > 0);

    let built = builder.build(&path, 5, None).unwrap();
    assert!(path.exists());
    assert!(!expected_tmp.exists(), "temp file must be renamed away");
    assert_eq!(built.sst_id(), 5);
    assert_eq!(built.first_key(), KeySlice::new(b"alpha", 20));
    assert_eq!(built.last_key(), KeySlice::new(b"gamma", 1));
    assert!(built.num_blocks() >= 2);
    assert_eq!(built.size(), fs::metadata(&path).unwrap().len());

    // Verify max_ts encoded in footer bytes 16..24 matches the highest entry ts (42).
    let raw = fs::read(&path).unwrap();
    let fstart = raw.len() - usize::from(SST_FOOTER_SIZE);
    let disk_max_ts = u64::from_be_bytes(raw[fstart + 16..fstart + 24].try_into().unwrap());
    assert_eq!(disk_max_ts, 42);

    // Reopen cleanly from disk and verify full scan, seek_to_first, and post-end next().
    let reopened = Arc::new(SsTable::open(5, None, FileObject::open(&path).unwrap()).unwrap());
    let expected: Vec<OwnedEntry> = input.iter().map(|&(k, ts, v)| entry(k, ts, v)).collect();
    let mut iter = SsTableIterator::create_and_seek_to_first(reopened).unwrap();
    assert_eq!(collect_iter(&mut iter), expected);

    assert!(!iter.is_valid());
    iter.next().unwrap();
    assert!(!iter.is_valid());

    iter.seek_to_first().unwrap();
    assert_eq!(iter.key(), KeySlice::new(b"alpha", 20));
}

#[test]
fn sstable_cross_block_mvcc_spill_and_seeks() {
    let dir = TempDir::new().unwrap();
    // block_size = 1 puts ("b", 5) at the end of Block 1 and ("b", 1) at the start of Block 2.
    let (_, sst) = build_sst(
        dir.path(),
        2,
        1,
        None,
        &[
            (b"a", 10, Some(b"va")),
            (b"b", 5, Some(b"vb5")),
            (b"b", 1, Some(b"vb1")),
            (b"c", 10, Some(b"vc")),
        ],
    );
    assert_eq!(sst.num_blocks(), 4);

    // Seeking ("b", 3) falls after Block 1's ("b", 5) and must spill into Block 2's ("b", 1).
    let mut iter = SsTableIterator::create_and_seek_to_key(sst, KeySlice::new(b"b", 3)).unwrap();
    assert!(iter.is_valid());
    assert_eq!(iter.key(), KeySlice::new(b"b", 1));
    assert_eq!(iter.value(), ValueRef::Put(b"vb1"));

    // Seeking before first_key lands on first entry; seeking past last_key is invalid.
    iter.seek_to_key(KeySlice::new(b"0", 100)).unwrap();
    assert_eq!(iter.key(), KeySlice::new(b"a", 10));

    iter.seek_to_key(KeySlice::new(b"z", 1)).unwrap();
    assert!(!iter.is_valid());
    iter.next().unwrap();
}

#[test]
fn sstable_max_key_and_value_size() {
    let dir = TempDir::new().unwrap();
    let max_len = usize::from(u16::MAX);
    let big_key = vec![b'k'; max_len];
    let big_val = vec![b'v'; max_len];
    let cache = Some(Arc::new(BlockCache::new(16)));

    let (path, _) = build_sst(
        dir.path(),
        7,
        4096,
        cache.clone(),
        &[(&big_key, 99, Some(&big_val))],
    );
    let reopened = Arc::new(SsTable::open(7, cache, FileObject::open(&path).unwrap()).unwrap());

    let iter =
        SsTableIterator::create_and_seek_to_key(reopened, KeySlice::new(&big_key, 99)).unwrap();
    assert!(iter.is_valid());
    assert_eq!(iter.key().bytes_ref(), big_key.as_slice());
    assert_eq!(iter.value(), ValueRef::Put(big_val.as_slice()));
}

// ---------------------------------------------------------------------------
// MVCC Point-Lookup Pruning
// ---------------------------------------------------------------------------

#[test]
fn sstable_may_contain_mvcc_bounds_and_bloom() {
    let dir = TempDir::new().unwrap();
    let (_, single_key_sst) = build_sst(
        dir.path(),
        10,
        4096,
        None,
        &[(b"a", 10, Some(b"v10")), (b"a", 5, Some(b"v5"))],
    );

    // ("a", 12) sorts before ("a", 10), yet read_ts=12 must still see ("a", 10).
    assert!(single_key_sst.may_contain(b"a", 12));
    assert!(single_key_sst.may_contain(b"a", 10));
    assert!(single_key_sst.may_contain(b"a", 5));
    // read_ts=4 is older than every version in this SST, so it is safely pruned.
    assert!(!single_key_sst.may_contain(b"a", 4));
    assert!(!single_key_sst.may_contain(b"0", 100));
    assert!(!single_key_sst.may_contain(b"b", 100));

    // Absent keys strictly inside [first_key, last_key] should be filtered out by the Bloom filter.
    let keys: Vec<Vec<u8>> = (0..100).map(|i| format!("k_{i:04}").into_bytes()).collect();
    #[allow(clippy::type_complexity)]
    let refs: Vec<(&[u8], u64, Option<&[u8]>)> = keys
        .iter()
        .map(|k| (k.as_slice(), 10, Some(b"v".as_slice())))
        .collect();
    let (_, wide_sst) = build_sst(dir.path(), 11, 4096, None, &refs);

    let passed = (0..200)
        .filter(|i| wide_sst.may_contain(format!("k_{i:04}_absent").as_bytes(), 10))
        .count();
    assert!(
        passed < 15,
        "Bloom filter failed to prune in-range absent keys: {passed}/200 passed"
    );
}

// ---------------------------------------------------------------------------
// On-Disk Corruption & OOM Guards
// ---------------------------------------------------------------------------

#[test]
fn block_meta_decode_oom_guard_and_corruption() {
    assert!(matches!(
        BlockMeta::decode(&[0u8; 7]),
        Err(StorageError::Corruption(_))
    ));

    // Valid CRC wrapping num_entries = u32::MAX in a tiny buffer: must return Corruption, never OOM.
    let mut oom_payload = u32::MAX.to_be_bytes().to_vec();
    let crc = crc32fast::hash(&oom_payload);
    oom_payload.extend_from_slice(&crc.to_be_bytes());
    assert!(matches!(
        BlockMeta::decode(&oom_payload),
        Err(StorageError::Corruption(_))
    ));

    // Valid CRC wrapping num_entries = 0.
    let mut zero_blocks = 0u32.to_be_bytes().to_vec();
    let crc = crc32fast::hash(&zero_blocks);
    zero_blocks.extend_from_slice(&crc.to_be_bytes());
    assert!(matches!(
        BlockMeta::decode(&zero_blocks),
        Err(StorageError::Corruption(_))
    ));
}

#[test]
fn sstable_open_rejects_corrupt_footer_meta_and_bloom() {
    let dir = TempDir::new().unwrap();
    let footer_len = usize::from(SST_FOOTER_SIZE);
    let (path, _) = build_sst(
        dir.path(),
        20,
        32,
        None,
        &[(b"a", 10, Some(b"val_a")), (b"b", 10, Some(b"val_b"))],
    );
    let orig = fs::read(&path).unwrap();
    let fstart = orig.len() - footer_len;
    let meta_off = u64::from_be_bytes(orig[fstart..fstart + 8].try_into().unwrap());
    let bloom_off = u64::from_be_bytes(orig[fstart + 8..fstart + 16].try_into().unwrap());
    let max_ts = u64::from_be_bytes(orig[fstart + 16..fstart + 24].try_into().unwrap());

    assert_open_corrupt(dir.path(), "empty.sst", &[]);
    assert_open_corrupt(dir.path(), "short.sst", &vec![0u8; footer_len - 1]);

    // Flipped footer byte -> CRC mismatch.
    let mut bad_footer_crc = orig.clone();
    bad_footer_crc[fstart] ^= 0x01;
    assert_open_corrupt(dir.path(), "bad_footer_crc.sst", &bad_footer_crc);

    // Wrong magic and wrong version (with recomputed valid footer CRC).
    let mut bad_magic = orig.clone();
    rewrite_footer(
        &mut bad_magic,
        meta_off,
        bloom_off,
        max_ts,
        VERSION_NUMBER,
        0xDEAD_BEEF,
    );
    assert_open_corrupt(dir.path(), "bad_magic.sst", &bad_magic);

    let mut bad_ver = orig.clone();
    rewrite_footer(
        &mut bad_ver,
        meta_off,
        bloom_off,
        max_ts,
        VERSION_NUMBER + 1,
        MAGIC_NUMBER,
    );
    assert_open_corrupt(dir.path(), "bad_ver.sst", &bad_ver);

    // Invalid section offsets (meta_offset >= bloom_offset).
    let mut bad_offsets = orig.clone();
    rewrite_footer(
        &mut bad_offsets,
        bloom_off,
        bloom_off,
        max_ts,
        VERSION_NUMBER,
        MAGIC_NUMBER,
    );
    assert_open_corrupt(dir.path(), "bad_offsets.sst", &bad_offsets);

    // Flipped entries count inside BlockMeta and flipped byte inside Bloom.
    let mut bad_meta = orig.clone();
    bad_meta[meta_off as usize] ^= 0x01;
    assert_open_corrupt(dir.path(), "bad_meta.sst", &bad_meta);

    let mut bad_bloom = orig.clone();
    bad_bloom[bloom_off as usize] ^= 0x01;
    assert_open_corrupt(dir.path(), "bad_bloom.sst", &bad_bloom);

    // Eager final-block span check: valid 1-block meta & bloom, but only 4 bytes before meta_offset
    // (leaving 0 bytes for the block payload after its 4-byte CRC).
    let (one_path, _) = build_sst(dir.path(), 21, 4096, None, &[(b"a", 1, Some(b"v"))]);
    let one = fs::read(&one_path).unwrap();
    let one_fstart = one.len() - footer_len;
    let one_meta_off =
        u64::from_be_bytes(one[one_fstart..one_fstart + 8].try_into().unwrap()) as usize;
    let one_bloom_off =
        u64::from_be_bytes(one[one_fstart + 8..one_fstart + 16].try_into().unwrap()) as usize;
    let mut truncated_span = vec![0u8; 4];
    truncated_span.extend_from_slice(&one[one_meta_off..]);
    let new_bloom_off = (4 + (one_bloom_off - one_meta_off)) as u64;
    rewrite_footer(
        &mut truncated_span,
        4,
        new_bloom_off,
        1,
        VERSION_NUMBER,
        MAGIC_NUMBER,
    );
    assert_open_corrupt(dir.path(), "truncated_last_block.sst", &truncated_span);
}

#[test]
fn sstable_corrupt_data_block_fails_on_read() {
    let dir = TempDir::new().unwrap();
    let (path, _) = build_sst(dir.path(), 22, 4096, None, &[(b"a", 10, Some(b"hello"))]);
    let orig = fs::read(&path).unwrap();

    // Flipping byte 0 corrupts the block payload; open() stays lazy and succeeds, read fails.
    let mut bad_payload = orig.clone();
    bad_payload[0] ^= 0xFF;
    fs::write(&path, &bad_payload).unwrap();
    let sst = Arc::new(SsTable::open(22, None, FileObject::open(&path).unwrap()).unwrap());
    assert!(matches!(
        sst.read_block(0),
        Err(StorageError::Corruption(_))
    ));
    assert!(matches!(
        SsTableIterator::create_and_seek_to_first(sst),
        Err(StorageError::Corruption(_))
    ));

    // Flipping the last byte before meta_offset corrupts Block 0's 4-byte CRC32.
    let fstart = orig.len() - usize::from(SST_FOOTER_SIZE);
    let meta_off = u64::from_be_bytes(orig[fstart..fstart + 8].try_into().unwrap()) as usize;
    let mut bad_crc = orig;
    bad_crc[meta_off - 1] ^= 0xFF;
    fs::write(&path, &bad_crc).unwrap();
    let sst = SsTable::open(22, None, FileObject::open(&path).unwrap()).unwrap();
    assert!(matches!(
        sst.read_block(0),
        Err(StorageError::Corruption(_))
    ));
}

// ---------------------------------------------------------------------------
// BlockCache
// ---------------------------------------------------------------------------

#[test]
fn block_cache_identity_isolation_and_error_recovery() {
    let dir = TempDir::new().unwrap();
    let cache = Arc::new(BlockCache::new(64));

    let (path_a, sst_a) = build_sst(
        dir.path(),
        100,
        1,
        Some(cache.clone()),
        &[(b"a", 10, Some(b"from_a")), (b"b", 10, Some(b"block_1"))],
    );
    let (_, sst_b) = build_sst(
        dir.path(),
        200,
        1,
        Some(cache),
        &[(b"a", 10, Some(b"from_b"))],
    );

    // Repeated cached reads return the exact same Arc<Block>.
    let b0_first = sst_a.read_block_cached(0).unwrap();
    let b0_second = sst_a.read_block_cached(0).unwrap();
    assert!(Arc::ptr_eq(&b0_first, &b0_second));

    // Distinct sst_ids sharing a cache must not collide on block_idx 0.
    let mut iter_b = SsTableIterator::create_and_seek_to_first(sst_b).unwrap();
    assert_eq!(iter_b.value(), ValueRef::Put(b"from_b"));
    iter_b.next().unwrap();

    // Corrupting the file on disk does not affect already-cached block 0,
    // while uncached block 1 returns Corruption and does not cache the error.
    let orig = fs::read(&path_a).unwrap();
    let mut corrupted = orig.clone();
    corrupted[0] ^= 0xFF;
    let fstart = orig.len() - usize::from(SST_FOOTER_SIZE);
    let meta_off = u64::from_be_bytes(orig[fstart..fstart + 8].try_into().unwrap()) as usize;
    corrupted[meta_off - 1] ^= 0xFF; // corrupt Block 1's CRC
    fs::write(&path_a, &corrupted).unwrap();

    assert!(Arc::ptr_eq(&b0_first, &sst_a.read_block_cached(0).unwrap()));
    assert!(matches!(
        sst_a.read_block_cached(1),
        Err(StorageError::Corruption(_))
    ));

    // Restoring disk bytes proves the earlier Corruption error was not cached.
    fs::write(&path_a, &orig).unwrap();
    assert!(sst_a.read_block_cached(1).is_ok());
}

// ---------------------------------------------------------------------------
// SstConcatIterator
// ---------------------------------------------------------------------------

#[test]
fn concat_iterator_empty_and_invalid_inputs() {
    let dir = TempDir::new().unwrap();

    let mut empty = SstConcatIterator::create_and_seek_to_first(vec![]).unwrap();
    assert!(!empty.is_valid());
    assert_eq!(empty.num_active_iterators(), 0);
    empty.next().unwrap();

    let (_, sst_ac) = build_sst(
        dir.path(),
        1,
        64,
        None,
        &[(b"a", 10, Some(b"va")), (b"c", 1, Some(b"vc"))],
    );
    let (_, sst_df) = build_sst(
        dir.path(),
        2,
        64,
        None,
        &[(b"d", 10, Some(b"vd")), (b"f", 1, Some(b"vf"))],
    );
    let (_, sst_ce) = build_sst(
        dir.path(),
        3,
        64,
        None,
        &[(b"c", 1, Some(b"vc_dup")), (b"e", 1, Some(b"ve"))],
    );

    let unsorted = vec![sst_df, sst_ac.clone()];
    let overlapping = vec![sst_ac, sst_ce];

    for bad in [unsorted, overlapping] {
        assert!(matches!(
            SstConcatIterator::create_and_seek_to_first(bad.clone()),
            Err(StorageError::InvalidInput(_))
        ));
        assert!(matches!(
            SstConcatIterator::create_and_seek_to_key(bad, KeySlice::new(b"a", 10)),
            Err(StorageError::InvalidInput(_))
        ));
    }
}

#[test]
fn concat_iterator_scan_and_boundary_seeks() {
    let dir = TempDir::new().unwrap();
    // 5 non-overlapping SSTs with intentional gaps: [k00, k01], [k04, k05], [k08, k09], ...
    let mut tables = Vec::new();
    let mut expected = Vec::new();
    for i in 0..5usize {
        let k1 = format!("k{:02}", i * 4).into_bytes();
        let k2 = format!("k{:02}", i * 4 + 1).into_bytes();
        let v1 = format!("v{i}_a").into_bytes();
        let v2 = format!("v{i}_b").into_bytes();
        let (_, sst) = build_sst(
            dir.path(),
            300 + i,
            64,
            None,
            &[(&k1, 10, Some(&v1)), (&k2, 10, Some(&v2))],
        );
        tables.push(sst);
        expected.push(entry(&k1, 10, Some(&v1)));
        expected.push(entry(&k2, 10, Some(&v2)));
    }

    // Full scan + num_active_iterators transitions (1 -> 0).
    let mut iter = SstConcatIterator::create_and_seek_to_first(tables.clone()).unwrap();
    assert_eq!(iter.num_active_iterators(), 1);
    assert_eq!(collect_iter(&mut iter), expected);
    assert_eq!(iter.num_active_iterators(), 0);
    iter.next().unwrap();

    // Seek before SST 0 -> lands on k00.
    let iter =
        SstConcatIterator::create_and_seek_to_key(tables.clone(), KeySlice::new(b"a", 1)).unwrap();
    assert_eq!(iter.key(), KeySlice::new(b"k00", 10));

    // Seek inside gap between SST 0 (..k01) and SST 1 (k04..) -> spills onto k04.
    let iter = SstConcatIterator::create_and_seek_to_key(tables.clone(), KeySlice::new(b"k02", 10))
        .unwrap();
    assert_eq!(iter.key(), KeySlice::new(b"k04", 10));

    // Exact boundary seek on last key of SST 2 (k09).
    let iter = SstConcatIterator::create_and_seek_to_key(tables.clone(), KeySlice::new(b"k09", 10))
        .unwrap();
    assert_eq!(iter.key(), KeySlice::new(b"k09", 10));

    // Seek past the last SST -> invalid, 0 active iterators, next() is a safe no-op.
    let mut past_end =
        SstConcatIterator::create_and_seek_to_key(tables, KeySlice::new(b"z99", 1)).unwrap();
    assert!(!past_end.is_valid());
    assert_eq!(past_end.num_active_iterators(), 0);
    past_end.next().unwrap();
}
