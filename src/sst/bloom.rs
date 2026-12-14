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

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{Result, require};

/// Space-efficient probabilistic set membership filter attached to each SSTable.
///
/// Before opening or binary-searching blocks in an SSTable on a point lookup (`get`), the engine
/// hashes the target user key (`farmhash::fingerprint32`) and calls [`Bloom::may_contain`]:
/// - `false` guarantees the key is **not** in this SSTable (zero false negatives), letting readers
///   skip the entire SSTable with zero disk I/O.
/// - `true` means the key **might** be present (bounded false positive rate), so the reader
///   proceeds to check the SSTable blocks.
///
/// # Bit & Wire Layout
///
/// Bits inside `filter` are packed LSB-first per byte (`byte = idx / 8`, `bit = idx % 8`,
/// mask `1 << bit`). When serialized via [`Bloom::encode`] / [`Bloom::decode`], the byte layout is:
///
/// ```text
/// +------------------------------------------+----------+
/// |          filter bitset (nbytes)          |  k (u8)  |
/// +------------------------------------------+----------+
///   bit 0..7 in byte 0, bit 8..15 in byte 1...   1 byte
/// ```
pub struct Bloom {
    /// Raw bit array storing `filter.len() * 8` bits, packed LSB-first within each byte.
    pub(crate) filter: Bytes,
    /// Number of probe positions (`1..=30`) generated per key via double hashing.
    pub(crate) k: u8,
}

/// Read-only bit-level indexing over a byte buffer (LSB-first within each byte).
pub trait BitSlice {
    /// Returns `true` if bit `idx` (`byte = idx / 8`, `bit = idx % 8`) is set.
    fn get_bit(&self, idx: usize) -> bool;

    /// Returns the total number of addressable bits (`byte_len * 8`).
    fn bit_len(&self) -> usize;
}

/// Mutable bit-level indexing over a byte buffer (LSB-first within each byte).
pub trait BitSliceMut {
    /// Sets (`val = true`) or clears (`val = false`) bit `idx` (`byte = idx / 8`, `bit = idx % 8`).
    fn set_bit(&mut self, idx: usize, val: bool);
}

impl<T: AsRef<[u8]>> BitSlice for T {
    fn get_bit(&self, idx: usize) -> bool {
        let pos = idx / 8;
        let offset = idx % 8;
        (self.as_ref()[pos] & (1 << offset)) != 0
    }

    fn bit_len(&self) -> usize {
        self.as_ref().len() * 8
    }
}

impl<T: AsMut<[u8]>> BitSliceMut for T {
    fn set_bit(&mut self, idx: usize, val: bool) {
        let pos = idx / 8;
        let offset = idx % 8;
        if val {
            self.as_mut()[pos] |= 1 << offset;
        } else {
            self.as_mut()[pos] &= !(1 << offset);
        }
    }
}

impl Bloom {
    /// Decodes a bloom filter from `[filter bytes | k (u8)]`.
    ///
    /// Expects `buf` to contain at least one filter byte plus the trailing 1-byte `k` trailer.
    pub fn decode(buf: &[u8]) -> Result<Self> {
        require!(buf.len() >= 2, Corruption, "no bloom bytes");
        let filter = &buf[..buf.len() - 1];
        let k = buf[buf.len() - 1];
        Ok(Self {
            filter: filter.to_vec().into(),
            k,
        })
    }

    /// Appends the encoded bloom filter (`[filter bytes | k (u8)]`) into `buf`.
    pub fn encode(&self, buf: &mut Vec<u8>) {
        buf.extend(&self.filter);
        buf.put_u8(self.k);
    }

    /// Computes the target `bits_per_key` (`m / n`) needed to achieve `false_positive_rate` (`p`)
    /// for `entries` (`n`) keys.
    ///
    /// Uses the standard optimal bloom filter sizing formula:
    ///
    /// ```text
    /// m = -n * ln(p) / (ln 2)^2
    /// bits_per_key = ceil(m / n)
    /// ```
    ///
    /// For example, `false_positive_rate = 0.01` (1%) gives ~10 bits per key.
    pub fn bloom_bits_per_key(entries: usize, false_positive_rate: f64) -> usize {
        let size = -(entries as f64) * false_positive_rate.ln() / std::f64::consts::LN_2.powi(2);
        let locs = (size / (entries as f64)).ceil();
        locs as usize
    }

    /// Builds a bloom filter from precomputed 32-bit key hashes (e.g. `farmhash::fingerprint32`).
    ///
    /// # How construction works
    ///
    /// 1. **Pick probe count `k`:** The optimal number of hash probes for a given bit-per-key ratio
    ///    is `k = (m / n) * ln(2) ≈ bits_per_key * 0.69`. Clamped to `1..=30`
    ///    (`k > 30` is reserved as a sentinel in [`may_contain`](Self::may_contain)).
    /// 2. **Size the bitset:** Allocates at least 64 bits (8 bytes) so very small SSTs aren't
    ///    degenerate, then rounds up to a whole-byte boundary (`nbytes * 8`) so `nbits` matches
    ///    `filter.bit_len()` during probing.
    /// 3. **Kirsch–Mitzenmacher double hashing:** Instead of running `k` separate hash functions,
    ///    computes one step size `delta = h.rotate_left(15)` (equivalently `(h >> 17) | (h << 15)`).
    ///    Because `h % nbits` only uses the low bits of `h`, rotating by 15 brings the unused high
    ///    bits down across byte boundaries (15 and 17 rather than 16 and 16). Repeatedly setting
    ///    bit `h % nbits` and advancing `h = h.wrapping_add(delta)` produces `k` distinct probe
    ///    positions per key.
    pub fn build_from_key_hashes(keys: &[u32], bits_per_key: usize) -> Self {
        let k = (bits_per_key as f64 * 0.69) as u32;
        let k = k.clamp(1, 30);
        let nbits = (keys.len() * bits_per_key).max(64);
        let nbytes = nbits.div_ceil(8);
        let nbits = nbytes * 8;
        let mut filter = BytesMut::with_capacity(nbytes);
        filter.resize(nbytes, 0);
        for mut h in keys.iter().copied() {
            let delta = h.rotate_left(15);
            for _ in 0..k {
                let idx = h as usize % nbits;
                filter.set_bit(idx, true);
                h = h.wrapping_add(delta)
            }
        }
        Self {
            filter: filter.freeze(),
            k: k as u8,
        }
    }

    /// Checks whether a 32-bit key hash `h` might be present in this SSTable.
    ///
    /// Replays the exact same `k` probe sequence used during [`build_from_key_hashes`](Self::build_from_key_hashes)
    /// (`delta = h.rotate_left(15)`, `idx = (h as usize) % nbits`, `h = h.wrapping_add(delta)`):
    /// - Returns `false` as soon as any probed bit is `0` (guaranteed absent).
    /// - Returns `true` if all `k` bits are `1` (possibly present).
    /// - If `self.k > 30`, conservatively returns `true` (RocksDB/LevelDB reservation for
    ///   short-filter encodings so unknown formats never cause false negatives).
    pub fn may_contain(&self, mut h: u32) -> bool {
        if self.k > 30 {
            // potential new encoding for short bloom filters
            true
        } else {
            let nbits = self.filter.bit_len();
            let delta = h.rotate_left(15);
            for _ in 0..self.k {
                let idx = (h as usize) % nbits;
                if !self.filter.get_bit(idx) {
                    return false;
                }
                h = h.wrapping_add(delta);
            }
            true
        }
    }
}
