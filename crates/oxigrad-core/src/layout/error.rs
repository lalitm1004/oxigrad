//! Error types for [`Shape`] and [`Layout`] construction and transformation.

use thiserror::Error;

/// Errors produced while building or transforming a [`Shape`](super::Shape)
/// or [`Layout`](super::Layout).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// An integer overflowed while computing a size or stride. The offending
    /// operation is named for diagnostics.
    #[error("integer overflow while calculating {operation}")]
    Overflow { operation: &'static str },

    /// An axis index was out of bounds for the layout's rank.
    #[error("axis {axis} out of bounds for rank {rank}")]
    BadAxis { axis: usize, rank: usize },

    /// A [`narrow`](super::Layout::narrow) requested a slice past the end of
    /// a dimension.
    #[error("narrow out of bounds: start {start} + len {len} exceeds dimension size {size}")]
    NarrowOutOfBounds {
        start: usize,
        len: usize,
        size: usize,
    },

    /// A broadcast target was incompatible with the source shape.
    #[error("cannot broadcast shape {from:?} to {to:?}")]
    BadBroadcast { from: Vec<usize>, to: Vec<usize> },

    /// Two shapes could not be broadcast to a common shape.
    #[error("shapes {a:?} and {b:?} are not broadcast-compatible")]
    Incompatible { a: Vec<usize>, b: Vec<usize> },

    /// An operation required row-major (contiguous) strides.
    #[error("operation requires a contiguous layout")]
    NotContiguous,

    /// A [`squeeze_axis`](super::Layout::squeeze_axis) targeted an axis whose
    /// dimension is not of size 1.
    #[error("cannot squeeze axis {axis} of size {size}; only size-1 axes can be squeezed")]
    NotSqueezable { axis: usize, size: usize },

    /// A [`reshape`](super::Layout::reshape) changed the total element count.
    #[error("cannot reshape from {from} to {to} elements")]
    ReshapeSizeMismatch { from: usize, to: usize },

    /// A permutation did not reorder every axis exactly once.
    #[error("invalid permutation {axes:?}")]
    InvalidPermutation { axes: Vec<usize> },

    /// An index tuple had the wrong length for the layout's rank.
    #[error("index rank {actual} does not match expected rank {expected}")]
    BadIndexRank { expected: usize, actual: usize },

    /// An index was out of bounds for its axis.
    #[error("index {index} out of bounds for axis {axis} of size {size}")]
    IndexOutOfBounds {
        axis: usize,
        index: usize,
        size: usize,
    },
}

/// Convenience alias for [`Result`]s carrying a [`LayoutError`].
pub type LayoutResult<T> = Result<T, LayoutError>;
