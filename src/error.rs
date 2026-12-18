use std::{
    io::{self, Error},
    sync::Arc,
};

use anyhow::anyhow;
use thiserror::Error;

/// Custom result type where the return type is [`StorageError`].
pub type Result<T> = std::result::Result<T, StorageError>;

/// Represents the custom error
#[derive(Error, Debug)]
pub enum StorageError {
    /// Filesystem and I/O failures during read/writes.
    #[error("i/o error: {0}")]
    IoError(#[from] io::Error),

    /// Any errors that don't need a well documented type or sometimes for convinience.
    #[error(transparent)]
    Any(#[from] anyhow::Error),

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

impl StorageError {
    pub(crate) fn from_arc(err: Arc<StorageError>) -> Self {
        use StorageError::*;
        match Arc::try_unwrap(err) {
            Ok(inner) => inner,
            Err(err_arc) => match err_arc.as_ref() {
                IoError(err) => IoError(Error::new(err.kind(), err.to_string())),
                Any(err) => Any(anyhow!("{err:#}")),
                InvalidInput(err_str) => InvalidInput(err_str.clone()),
                Closed => Closed,
                Corruption(err_str) => Corruption(err_str.clone()),
                WriteConflict(err_str) => WriteConflict(err_str.clone()),
            },
        }
    }
}

/// Returns early from the current function with a [`StorageError`].
///
/// Works for both unit variants (like `yeet!(Closed)`) and `String`-backed variants with
/// `format!`-style arguments (like `yeet!(InvalidInput, "key is empty")`).
macro_rules! yeet {
    ($no_arg:ident) => {
        return ::std::result::Result::Err($crate::error::StorageError::$no_arg)
    };
    ($variant:ident, $($args:tt)+) => {
        return ::std::result::Result::Err(
            $crate::error::StorageError::$variant(::std::format!($($args)+))
        )
    };
}

/// Checks a condition and returns early with a [`StorageError`] if it is false.
///
/// Built on top of [`yeet!`] so the error message is only formatted when `cond` fails.
/// Supports both unit variants (`ensure!(!closed, Closed)`) and formatted message
/// variants (`ensure!(crc == expected, Corruption, "checksum mismatch")`).
macro_rules! require {
    ($cond:expr, $no_arg:ident) => {
        if !$cond {
            ::std::eprintln!("requirement `{}` failed ({}:{})",
                ::std::stringify!($cond),
                ::std::file!(), ::std::line!(),
            );
            $crate::error::yeet!($no_arg);
        }
    };
    ($cond:expr, $variant:ident, $($args:tt)+) => {
        if !$cond {
            ::std::eprintln!("requirement `{}` failed ({}:{})",
                ::std::stringify!($cond),
                ::std::file!(), ::std::line!(),
            );
            $crate::error::yeet!($variant, $($args)+);
        }
    };
}

pub(crate) use {require, yeet};
