//! Error types for tensor construction, indexing, and metadata computation.
//!
//! All fallible tensor operations return a [`TensorError`] rather than
//! panicking, so invalid input is surfaced to the caller to handle.

use thiserror::Error;

/// Errors that can arise while working with tensors.
#[derive(Debug, Error)]
pub enum TensorError {
    /// The flat data length does not match the shape's element count.
    #[error("data length does not match shape: expected {expected} elements, got {actual}")]
    DataSizeMismatch { expected: usize, actual: usize },

    /// The number of indices does not match the tensor's rank.
    #[error("incorrect number of indices: expected {expected}, got {actual}")]
    InvalidIndexRank { expected: usize, actual: usize },

    /// An index is out of bounds for its dimension.
    #[error("index {index} is out of bounds for dimension {dimension} (size: {size})")]
    IndexOutOfBounds {
        dimension: usize,
        index: usize,
        size: usize,
    },

    /// An integer overflow occurred during a metadata computation.
    #[error("integer overflow while calculating {operation}")]
    Overflow { operation: &'static str },

    /// An internal invariant was violated: a computed offset exceeds the data length.
    #[error(
        "internal tensor invariant violated: calculated offset {offset} exceeds data length {data_len}"
    )]
    InvalidStorageOffset { offset: usize, data_len: usize },
}
