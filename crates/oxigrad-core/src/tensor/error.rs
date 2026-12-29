//! Error types for the [`Tensor`](super::Tensor) type.

use thiserror::Error;

use crate::layout::LayoutError;

/// Errors produced while constructing or transforming a tensor.
#[derive(Debug, Error)]
pub enum TensorError {
    /// A layout operation failed (broadcast, reshape, transpose, ...).
    #[error(transparent)]
    Layout(#[from] LayoutError),

    /// The provided data length does not match the requested shape.
    #[error("data length {actual} does not match shape size {expected}")]
    DataSizeMismatch { expected: usize, actual: usize },

    /// Two tensors live on different devices.
    #[error("tensors on different devices: {a:?} vs {b:?}")]
    DeviceMismatch { a: String, b: String },

    /// A reduction axis was out of bounds for the tensor's rank.
    #[error("axis {axis} out of bounds for rank {rank}")]
    BadAxis { axis: usize, rank: usize },

    /// An operation required a scalar tensor.
    #[error("expected a scalar tensor, got {size} elements")]
    NotScalar { size: usize },

    /// Matrix multiplication requires rank at least 2.
    #[error("matmul requires rank >= 2, got {a} and {b}")]
    MatmulRank { a: usize, b: usize },

    /// The inner dimensions of a matmul did not agree.
    #[error("matmul inner dimensions differ: {a} vs {b}")]
    MatmulInner { a: usize, b: usize },

    /// The batch dimensions of a matmul did not agree.
    #[error("matmul batch dimensions differ: {a:?} vs {b:?}")]
    MatmulBatch { a: Vec<usize>, b: Vec<usize> },

    /// Concatenation requires shapes that match except along the concat axis.
    #[error("cannot concat shapes {a:?} and {b:?} along axis {axis}")]
    ConcatShape {
        a: Vec<usize>,
        b: Vec<usize>,
        axis: usize,
    },

    /// An autograd operation was requested on an untracked tensor.
    #[error("tensor is not tracked by an autograd graph")]
    NotTracked,
}

/// Convenience alias for [`Result`]s carrying a [`TensorError`].
pub type TensorResult<T> = Result<T, TensorError>;
