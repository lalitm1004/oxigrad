//! The [`Shape`] type: a tensor's dimensions, independent of strides and
//! offset.

use crate::layout::error::{LayoutError, LayoutResult};

/// A tensor's axis sizes plus the total element count.
///
/// A scalar has an empty dimension list and a size of `1`. The total `size` is
/// the product of the dimensions, computed once at construction so it is never
/// recomputed and so overflow is caught up front rather than in a later
/// stride or offset calculation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    size: usize,
    dims: Vec<usize>,
}

impl Shape {
    /// Constructs a shape from its axis sizes.
    ///
    /// Returns [`LayoutError::Overflow`] if the total element count does not
    /// fit in `usize`.
    pub fn new(dims: impl Into<Vec<usize>>) -> LayoutResult<Self> {
        let dims = dims.into();

        let size = dims
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(LayoutError::Overflow {
                operation: "shape size calculation",
            })?;

        Ok(Self { size, dims })
    }

    /// The axis sizes, from outermost to innermost.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The number of axes. A scalar has rank `0`.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// The total number of elements (the product of the dimensions).
    pub fn size(&self) -> usize {
        self.size
    }

    /// Whether this shape has no axes (i.e. it is a scalar).
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }
}
