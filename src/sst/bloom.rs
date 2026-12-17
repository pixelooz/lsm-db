// Copyright (c) 2022-2026 Alex Chi Z
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Copyright 2021 TiKV Project Authors. Licensed under Apache-2.0.

use bytes::{Bytes, BytesMut};

use crate::error::{Result, require};

/// Minimum number of bits allocated for any built bloom filter (8 bytes), preventing degenerate
/// tiny filters on small or empty SSTables.
const MIN_BLOOM_BITS: usize = 64;

/// Minimum valid encoded bloom filter size: `>= 1` byte filter + `1` byte `k` + `4` bytes CRC32.
const MIN_ENCODED_LEN: usize = 6;

/// Minimum allowed number of double-hashing probe rounds per key.
const MIN_K: u8 = 1;

/// Maximum allowed number of double-hashing probe rounds per key (`decode` rejects `k > 30`).
const MAX_K: u8 = 30;

/// Read-only bit-level view over a byte buffer (LSB-first within each byte: `byte = idx / 8`,
/// `bit = idx % 8`).
trait BitSlice {
    /// Returns `true` if bit `idx` is set to `1`.
    fn get_bit(&self, idx: usize) -> bool;

    /// Returns the total bit capacity (`byte_len * 8`).
    fn bit_len(&self) -> usize;
}

/// Mutable bit-level view over a byte buffer (LSB-first within each byte).
trait BitSliceMut {
    /// Sets bit `idx` (`byte = idx / 8`, `bit = idx % 8`) to `1`.
    fn set_bit(&mut self, idx: usize);
}

impl<T: AsRef<[u8]>> BitSlice for T {
    fn get_bit(&self, idx: usize) -> bool {
        let pos = idx / 8;
        let offset = idx % 8;
        (self.as_ref()[pos] & (1u8 << offset)) != 0
    }

    fn bit_len(&self) -> usize {
        self.as_ref().len() * 8
    }
}

impl<T: AsMut<[u8]>> BitSliceMut for T {
    fn set_bit(&mut self, idx: usize) {
        let pos = idx / 8;
        let offset = idx % 8;
        self.as_mut()[pos] |= 1u8 << offset;
    }
}

/// Space-efficient probabilistic membership filter attached to an SSTable.
///
/// On a point lookup (`get`), hashing the target user key with `farmhash::fingerprint32` and
/// calling [`Bloom::may_contain_key`] (or [`Bloom::may_contain`]) lets readers skip an entire
/// SSTable with zero block reads when the filter returns `false` (zero false negatives; bounded
/// false positives).
///
/// # Bit & Wire Layout (big-endian)
///
/// Bits in `filter` are packed LSB-first per byte (`byte = idx / 8`, `bit = idx % 8`, mask
/// `1u8 << bit`). When serialized by [`Bloom::encode`] / [`Bloom::decode`], the byte layout is:
///
/// ```text
/// +-----------------------------------+--------+--------------+
/// |      filter bitset (nbytes)       | k (u8) | crc32 (u32)  |
/// +-----------------------------------+--------+--------------+
/// |<----------- covered by crc32 ----------->|
///   nbytes >= 1                         1 byte    4 bytes (BE)
/// ```
///
/// # Invariants
///
/// - Encoded length is at least `MIN_ENCODED_LEN` (`6` bytes: non-empty `filter`, `k`, and CRC32).
/// - `k` is always in `1..=30` (`MIN_K..=MAX_K`) for built and decoded filters.
/// - `crc32` covers `filter || k` in big-endian byte order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bloom {
    /// Raw bitset buffer holding `filter.len() * 8` bits, packed LSB-first within each byte.
    filter: Bytes,
    /// Number of double-hashing probe rounds (`1..=30`) checked per key.
    k: u8,
}

impl Bloom {
    /// Computes the target `bits_per_key` (`m / n`) needed to achieve `false_positive_rate` (`p`).
    ///
    /// Uses the standard bloom filter sizing formula `ceil(-ln(p) / (ln 2)^2)` (for example,
    /// `0.01` gives `10` bits per key). Out-of-range or non-finite rates (`<= 0.0`, `>= 1.0`,
    /// `NaN`, `inf`) fall back to `1` bit per key, and valid values always return at least `1`.
    pub fn bloom_bits_per_key(_entries: usize, false_positive_rate: f64) -> usize {
        if !false_positive_rate.is_finite()
            || false_positive_rate <= 0.0
            || false_positive_rate >= 1.0
        {
            return 1;
        }
        let bits = (-false_positive_rate.ln() / std::f64::consts::LN_2.powi(2)).ceil();
        (bits as usize).max(1)
    }

    /// Builds a [`Bloom`] filter from precomputed 32-bit key hashes (e.g. `farmhash::fingerprint32`).
    ///
    /// # How construction works
    ///
    /// 1. **Pick probe count `k`:** Uses `floor(bits_per_key * 0.69)` (approximating
    ///    `(m / n) * ln(2)`) clamped to `1..=30` (`MIN_K..=MAX_K`).
    /// 2. **Size the bitset:** Allocates `max(keys.len() * bits_per_key, 64)` bits (using
    ///    `saturating_mul`), rounded up to whole bytes (`nbytes * 8`) so `nbits` matches
    ///    `filter.bit_len()` during probing.
    /// 3. **Kirsch–Mitzenmacher double hashing:** Rather than running `k` separate hash functions,
    ///    rotates `h` by 15 (`delta = h.rotate_left(15)`, i.e. `(h >> 17) | (h << 15)`) to mix the
    ///    upper bits across byte boundaries into the low bits used by `% nbits`. Each of the `k`
    ///    rounds sets bit `(h as usize) % nbits` and advances `h = h.wrapping_add(delta)`.
    pub fn build_from_key_hashes(keys: &[u32], bits_per_key: usize) -> Self {
        let k =
            (((bits_per_key as f64) * 0.69) as u32).clamp(u32::from(MIN_K), u32::from(MAX_K)) as u8;
        let nbits = keys.len().saturating_mul(bits_per_key).max(MIN_BLOOM_BITS);
        let nbytes = nbits.div_ceil(8);
        let nbits = nbytes * 8;

        let mut filter = BytesMut::with_capacity(nbytes);
        filter.resize(nbytes, 0);

        for &key_hash in keys {
            let mut h = key_hash;
            let delta = h.rotate_left(15);
            for _ in 0..k {
                let bit_pos = (h as usize) % nbits;
                filter.set_bit(bit_pos);
                h = h.wrapping_add(delta);
            }
        }
        Self {
            filter: filter.freeze(),
            k,
        }
    }

    /// Appends this bloom filter to `buffer` as `[filter bytes | k (u8) | crc32 (u32 BE)]`,
    /// where `crc32` covers both `filter` and `k`.
    pub fn encode(&self, buffer: &mut Vec<u8>) {
        let start = buffer.len();
        buffer.reserve(self.filter.len() + 5);
        buffer.extend_from_slice(&self.filter);
        buffer.push(self.k);
        let crc = crc32fast::hash(&buffer[start..]);
        buffer.extend_from_slice(&crc.to_be_bytes());
    }

    /// Decodes a [`Bloom`] filter from `[filter bytes | k (u8) | crc32 (u32 BE)]`.
    ///
    /// Returns [`StorageError::Corruption`](crate::error::StorageError::Corruption) if:
    /// - `buffer.len() < 6` (`MIN_ENCODED_LEN`: requires `>= 1` filter byte, `1` byte `k`, `4` bytes CRC32),
    /// - the trailing big-endian `crc32` does not match `crc32fast::hash(&buffer[..len - 4])`, or
    /// - `k` falls outside `1..=30` (`MIN_K..=MAX_K`).
    pub fn decode(buffer: &[u8]) -> Result<Self> {
        require!(
            buffer.len() >= MIN_ENCODED_LEN,
            Corruption,
            "bloom filter buffer too short: {} bytes (minimum {MIN_ENCODED_LEN})",
            buffer.len()
        );
        let (payload, crc_bytes) = buffer.split_at(buffer.len() - 4);
        let expected_crc = u32::from_be_bytes(
            crc_bytes
                .try_into()
                .expect("crc_bytes is guaranteed to be 4 bytes"),
        );
        let actual_crc = crc32fast::hash(payload);
        require!(
            actual_crc == expected_crc,
            Corruption,
            "bloom filter checksum mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        );
        let (&k, filter_slice) = payload
            .split_last()
            .expect("payload has at least 2 bytes when buffer.len() >= 6");
        require!(
            (MIN_K..=MAX_K).contains(&k),
            Corruption,
            "invalid bloom filter hash count k={k}, expected {MIN_K}..={MAX_K}"
        );
        Ok(Self {
            filter: Bytes::copy_from_slice(filter_slice),
            k,
        })
    }

    /// Returns `true` if the 32-bit key hash `h` might belong to this SSTable, or `false` if it
    /// is definitely absent.
    ///
    /// Replays the same `k` double-hashing probes as [`build_from_key_hashes`](Self::build_from_key_hashes)
    /// (`delta = h.rotate_left(15)`, `bit_pos = (h as usize) % nbits`, `h = h.wrapping_add(delta)`).
    /// Returns `false` immediately if the filter bitset is empty (`nbits == 0`) or any probed bit
    /// is `0`.
    pub fn may_contain(&self, mut h: u32) -> bool {
        let nbits = self.filter.bit_len();
        if nbits == 0 {
            return false;
        }
        let delta = h.rotate_left(15);
        for _ in 0..self.k {
            let bit_pos = (h as usize) % nbits;
            if !self.filter.get_bit(bit_pos) {
                return false;
            }
            h = h.wrapping_add(delta);
        }
        true
    }

    /// Convenience wrapper that hashes `user_key` with `farmhash::fingerprint32` and calls
    /// [`may_contain`](Self::may_contain).
    pub fn may_contain_key(&self, user_key: &[u8]) -> bool {
        self.may_contain(farmhash::fingerprint32(user_key))
    }
}
