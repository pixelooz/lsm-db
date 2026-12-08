use std::io;

use thiserror::Error;

/// Custom result type where the return type is [`StorageError`].
pub type Result<T> = std::result::Result<T, StorageError>;

/// Represents the custom error
#[derive(Error, Debug)]
pub enum StorageError {
    /// Filesystem and I/O failures during read/writes.
    #[error("i/o error: {0}")]
    IoError(#[from] io::Error),

    /// Caller Violations.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// For actions performed on a closed db.
    #[error("engine closed")]
    Closed,

    /// Corruption in data like mismatched checksums, malformed on disk data, etc.
    #[error("data corruption: {0}")]
    Corruption(String),

    /// Write conflict in transaction.
    #[error("transactional write conflict: {0}")]
    WriteConflict(String),
}
