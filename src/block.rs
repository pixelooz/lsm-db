pub mod builder;
pub mod iterator;

pub use builder::BlockBuilder;
pub use iterator::BlockIterator;

use bytes::{Buf, BufMut, Bytes};

use crate::{
    error::{Result, require, yeet},
    key::MAX_KEY_LEN,
};

/// Size in bytes of a `u16` length/offset field on disk.
pub(crate) const SIZEOF_U16: usize = size_of::<u16>();

/// Size in bytes of a `u64` timestamp field on disk.
pub(crate) const SIZEOF_U64: usize = size_of::<u64>();

/// Minimum byte length of an encoded block entry (`overlap_len` + `rest_len` + `ts` + `kind`).
pub(crate) const MIN_ENTRY_LEN: usize = 13;

/// Entry kind tag for a live `Put` value.
pub(crate) const KIND_PUT: u8 = 1;

/// Entry kind tag for a deletion tombstone.
pub(crate) const KIND_DELETE: u8 = 0;

/// Smallest unit of disk read and caching inside an SSTable.
///
/// Stores sorted `(key, ts, value)` entries in `data` (prefix-compressed against the first key)
/// and their byte starting positions in `offsets` so readers can binary-search directly into a
/// block.
///
/// # Wire Format (big-endian)
///
/// ```text
/// +----------------------------------+-------------------------+-------------------+
/// |           Data Section           |     Offset Trailer      |      Footer       |
/// +----------------------------------+-------------------------+-------------------+
/// | Entry 0 | Entry 1 | ... | EntryN | Off 0 (u16) ... Off N   | entry_count (u16) |
/// +----------------------------------+-------------------------+-------------------+
/// ```
///
/// Each `Entry` in `data`:
///
/// ```text
/// +-------------------+----------------+--------------------+----------+-----------+-----------------------+
/// | overlap_len (u16) | rest_len (u16) | rest_key (rest_len)| ts (u64) | kind (u8) | [if kind == KIND_PUT] |
/// +-------------------+----------------+--------------------+----------+-----------+-----------------------+
///                                                                                  | val_len (u16) | val   |
///                                                                                  +-----------------------+
/// ```
///
/// - `kind = 0` (`KIND_DELETE`): tombstone, no `val_len` or `val` bytes follow.
/// - `kind = 1` (`KIND_PUT`): live value, followed by `val_len (u16)` and `val` bytes.
#[derive(Debug)]
pub struct Block {
    /// Concatenated serialized entries (`overlap_len | rest_len | rest_key | ts | kind | [val_len | val]`).
    pub(crate) data: Vec<u8>,
    /// Starting byte offset of each entry inside `data`, in sorted key order.
    pub(crate) offsets: Vec<u16>,
}

impl Block {
    /// Returns the number of entries stored in this block.
    pub fn num_entries(&self) -> usize {
        self.offsets.len()
    }

    /// Serializes the block into the on-disk wire layout documented on [`Block`].
    ///
    /// Format: `[data | offsets (u16 BE each) | entry_count (u16 BE)]`.
    pub fn encode(&self) -> Bytes {
        let cap_req = self.data.len() + self.offsets.len() * 2 + 2;
        let mut buffer = Vec::with_capacity(cap_req);
        buffer.put(&self.data[..]);
        for offset in self.offsets.iter().copied() {
            buffer.put_u16(offset);
        }
        // TODO: when adding tracing in future, this can be logged as an WARN(?).
        let count = u16::try_from(self.offsets.len()).unwrap_or(u16::MAX);
        buffer.put_u16(count);
        buffer.into()
    }

    /// Decodes a serialized block from the wire layout documented on [`Block`] and validates its
    /// offsets and entry framing.
    ///
    /// Returns [`Corruption`](crate::error::StorageError::Corruption) if the buffer is truncated,
    /// offsets are out of order or out of bounds, or any entry header/payload is malformed.
    pub fn decode(block: &[u8]) -> Result<Block> {
        require!(block.len() >= 2, Corruption, "block len less than 2");
        let entries = usize::from((&block[block.len() - 2..]).get_u16());
        require!(entries >= 1, Corruption, "entry count should be > 1",);
        let offset_size = entries * 2;
        let data_end = match block.len().checked_sub(offset_size + 2) {
            Some(idx) if idx > 0 => idx,
            _ => yeet!(Corruption, "invalid data len"),
        };
        let offset_raw = &block[data_end..block.len() - 2];
        let mut offsets = Vec::with_capacity(offset_raw.len() / 2);
        for mut chunk in offset_raw.chunks(2) {
            if chunk.len() != 2 {
                yeet!(Corruption, "invalid offset size: {}", chunk.len());
            }
            offsets.push(chunk.get_u16());
        }
        require!(
            offsets[0] == 0,
            Corruption,
            "first offset doesn't point to zero"
        );
        let mut first_key_len = 0;
        // Validate all offsets before decoding entries so `offsets[idx + 1]` cannot panic when
        // slicing `&block[start..end]`.
        for idx in 0..entries {
            require!(
                usize::from(offsets[idx]) < data_end,
                Corruption,
                "offset points to an index after data end"
            );
            if idx > 0 {
                require!(
                    offsets[idx - 1] < offsets[idx],
                    Corruption,
                    "offset is not strictly increasing"
                );
            }
        }
        for idx in 0..entries {
            let start = usize::from(offsets[idx]);
            let end = if idx + 1 < entries {
                usize::from(offsets[idx + 1])
            } else {
                data_end
            };
            let mut entry = &block[start..end];
            require!(
                entry.len() >= MIN_ENTRY_LEN,
                Corruption,
                "entry smaller than min entry length",
            );
            let overlap_len = usize::from(entry.get_u16());
            let rest_len = usize::from(entry.get_u16());
            if idx == 0 {
                // Entry 0 serves as the prefix base for the rest of the block, so it stores
                // the full non-empty key.
                require!(
                    overlap_len == 0 && rest_len >= 1,
                    Corruption,
                    "overlap should be 0 and rest_len >= 1"
                );
                first_key_len = rest_len;
            } else {
                require!(
                    overlap_len <= first_key_len,
                    Corruption,
                    "overlap exceeds first key len"
                );
                let curr_key_len = overlap_len + rest_len;
                require!(
                    (1..=MAX_KEY_LEN).contains(&curr_key_len),
                    Corruption,
                    "current key len not under bounds"
                );
            }
            // Strict `>` guarantees 1 remaining byte for the `kind` tag read right below.
            require!(entry.len() > rest_len + 8, Corruption, "key is truncated");
            entry.advance(rest_len + 8);
            match entry.get_u8() {
                // Tombstones carry no value length/payload; `Put` always writes a `u16` length
                // so `Put(b"")` stays distinct.
                KIND_DELETE => {}
                KIND_PUT => {
                    require!(entry.len() >= 2, Corruption, "put doesn't have val");
                    let val_len = usize::from(entry.get_u16());
                    require!(
                        entry.len() >= val_len,
                        Corruption,
                        "entry is smaller than expected size"
                    );
                    entry.advance(val_len);
                }
                val => yeet!(Corruption, "expected either 0 or 1 but got {val}"),
            }
            // Ensure adjacent offsets pack entries tightly with no unparsed trailing gap bytes.
            require!(
                entry.is_empty(),
                Corruption,
                "there should be no trailing bytes left"
            );
        }
        Ok(Block {
            offsets,
            data: Vec::from(&block[..data_end]),
        })
    }
}
