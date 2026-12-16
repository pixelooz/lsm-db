use std::{cmp, ops::Bound};

use bytes::Bytes;

/// Max value length supported by on disk u16 length prefixes.
pub const MAX_VAL_LEN: usize = 65535;

/// Max key length supported by on disk u16 length prefixes.
pub const MAX_KEY_LEN: usize = 65535;

/// Largest Timestamp (sorts first for a user key).
pub const TS_MAX: u64 = u64::MAX;

/// Smallest Timestamp (sorts last for a user key).
pub const TS_MIN: u64 = 0;

/// Represents the user-key with timestamp for the storage engine. Key is any type that can be
/// borrowed as a slice of u8.
#[derive(Debug, Clone, Copy, Default)]
pub struct Key<T: AsRef<[u8]>> {
    key: T,
    ts: u64,
}

impl<T: AsRef<[u8]>> PartialEq for Key<T> {
    fn eq(&self, other: &Self) -> bool {
        self.raw_bytes_ref() == other.raw_bytes_ref() && self.ts == other.ts
    }
}

impl<T: AsRef<[u8]>> Eq for Key<T> {}

impl<T: AsRef<[u8]>> Ord for Key<T> {
    fn cmp(&self, other: &Self) -> cmp::Ordering {
        self.raw_bytes_ref()
            .cmp(other.raw_bytes_ref())
            .then(self.ts().cmp(&other.ts()).reverse())
    }
}

impl<T: AsRef<[u8]>> PartialOrd for Key<T> {
    fn partial_cmp(&self, other: &Self) -> Option<cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Represents [`Key`] borrowed as a slice of u8.
pub type KeySlice<'a> = Key<&'a [u8]>;

/// Represents [`Key`] as an owned vector.
pub type KeyVec = Key<Vec<u8>>;

/// Represents [`Key`] as owned/cloned [`Bytes`].
pub type KeyBytes = Key<Bytes>;

impl<T: AsRef<[u8]>> Key<T> {
    /// Constructs a new key from given params.
    pub fn new(key: T, ts: u64) -> Self {
        Self { key, ts }
    }

    /// Returns borrowed user-key bytes.
    pub fn raw_bytes_ref(&self) -> &[u8] {
        self.key.as_ref()
    }

    /// Returns whether the key is empty or not.
    pub fn is_empty(&self) -> bool {
        self.key.as_ref().is_empty()
    }

    /// Returns timestamp.
    pub fn ts(&self) -> u64 {
        self.ts
    }

    /// Returns the length of the user key.
    pub fn len(&self) -> usize {
        self.raw_bytes_ref().len()
    }

    /// Consumes self and returns owned key and timestamp.
    pub fn into_inner(self) -> (T, u64) {
        (self.key, self.ts)
    }

    /// Returns a borrowed view into [`Key`] as [`KeySlice`].
    pub fn as_key_slice(&self) -> KeySlice<'_> {
        Key {
            key: self.key.as_ref(),
            ts: self.ts,
        }
    }
}

impl KeySlice<'_> {
    /// Copies the key and timestamp into an owned [`KeyVec`].
    pub fn to_key_vec(self) -> KeyVec {
        Key {
            key: self.key.to_vec(),
            ts: self.ts,
        }
    }

    /// Copies the key and timestamp into an owned [`KeyBytes`].
    pub fn to_key_bytes(self) -> KeyBytes {
        Key {
            key: Bytes::copy_from_slice(self.key),
            ts: self.ts,
        }
    }
}

impl KeyVec {
    /// Returns an empty [`KeyVec`] with timestamp [`MIN_TS`].
    pub fn empty() -> Self {
        Key {
            key: vec![],
            ts: TS_MIN,
        }
    }

    /// Clears the key buffer (keeping its capacity) and resets the timestamp to [`MIN_TS`].
    pub fn clear(&mut self) {
        self.key.clear();
        self.ts = TS_MIN;
    }

    /// Overwrites this key from `slice`, reusing the existing buffer.
    pub fn set_from_slice(&mut self, slice: KeySlice<'_>) {
        self.key.clear();
        self.key.copy_from_slice(slice.raw_bytes_ref());
    }

    /// Updates the timestamp.
    pub fn set_ts(&mut self, ts: u64) {
        self.ts = ts
    }

    /// Appends raw bytes to the user key.
    pub fn append_user_key(&mut self, data: &[u8]) {
        self.key.extend_from_slice(data);
    }

    /// Moves the key buffer into a [`KeyBytes`] without copying.
    pub fn into_key_bytes(self) -> KeyBytes {
        Key {
            key: Bytes::from(self.key),
            ts: self.ts,
        }
    }
}

/// Borrowed value stored alongside a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueRef<'a> {
    /// Live value slice (can be empty).
    Put(&'a [u8]),
    /// Deletion tombstone.
    Delete,
}

/// Owned value stored alongside a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    /// Live owned value, allows for empty values.
    Put(Bytes),
    /// For Deletion tombstones.
    Delete,
}

impl Value {
    /// Returns a borrowed [`ValueRef`] view of this value.
    pub fn as_ref(&self) -> ValueRef<'_> {
        match self {
            Value::Put(bytes) => ValueRef::Put(bytes),
            Value::Delete => ValueRef::Delete,
        }
    }

    /// Returns true if this is a tombstone.
    pub fn is_delete(&self) -> bool {
        matches!(self, Value::Delete)
    }
}

impl ValueRef<'_> {
    /// Copies this borrowed value into an owned [`Value`].
    pub fn to_owned(self) -> Value {
        match self {
            ValueRef::Put(items) => Value::Put(Bytes::copy_from_slice(items)),
            ValueRef::Delete => Value::Delete,
        }
    }

    /// Returns true if this is a tombstone.
    pub fn is_delete(&self) -> bool {
        matches!(self, ValueRef::Delete)
    }

    /// Returns the value bytes, or `None` if this is a tombstone.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            ValueRef::Put(items) => Some(items),
            ValueRef::Delete => None,
        }
    }
}

/// Converts user-key scan bounds into timestamped [`KeyBytes`] bounds at `read_ts`.
///
/// Because keys sort by user key ascending and timestamp descending, the boundary timestamps differ
/// so excluded keys skip all versions and included upper keys still catch every version.
pub fn map_user_bounds(
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    read_ts: u64,
) -> (Bound<KeyBytes>, Bound<KeyBytes>) {
    let lower = match lower {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(key) => {
            let key = Bytes::copy_from_slice(key);
            let lower_key = KeyBytes::new(key, read_ts);
            Bound::Included(lower_key)
        }
        Bound::Excluded(key) => {
            let key = Bytes::copy_from_slice(key);
            let lower_key = KeyBytes::new(key, TS_MIN);
            Bound::Excluded(lower_key)
        }
    };
    let upper = match upper {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(key) => {
            let key = Bytes::copy_from_slice(key);
            let upper_key = KeyBytes::new(key, TS_MIN);
            Bound::Included(upper_key)
        }
        Bound::Excluded(key) => {
            let key = Bytes::copy_from_slice(key);
            let upper_key = KeyBytes::new(key, TS_MAX);
            Bound::Excluded(upper_key)
        }
    };
    (lower, upper)
}
