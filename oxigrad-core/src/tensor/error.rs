use thiserror::Error;

#[derive(Debug, Error)]
pub enum TensorError {
    // Construction errors
    #[error("data length does not match shape: expected {expected} elements, got {actual}")]
    DataSizeMismatch { expected: usize, actual: usize },

    // Indexing errors
    #[error("incorrect number of indices: expected {expected}, got {actual}")]
    InvalidIndexRank { expected: usize, actual: usize },

    #[error("index {index} is out of bounds for dimension {dimension} (size: {size})")]
    IndexOutOfBounds {
        dimension: usize,
        index: usize,
        size: usize,
    },

    // Arithmetic / metadata errors
    #[error("integer overflow while calculating {operation}")]
    Overflow { operation: &'static str },

    // Internal consistency
    #[error(
        "internal tensor invariant violated: calculated offset {offset} exceeds data length {data_len}"
    )]
    InvalidStorageOffset { offset: usize, data_len: usize },
}
