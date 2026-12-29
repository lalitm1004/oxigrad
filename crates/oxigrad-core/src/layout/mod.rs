//! A [`Layout`]: how a tensor's logical elements map onto a flat buffer.
//!
//! A layout bundles a [`Shape`] with a stride per axis and an offset into the
//! buffer. Together these describe a *view*: reshaping, transposing, slicing,
//! and broadcasting all become pure metadata changes that never touch the
//! underlying data. Strides are measured in elements (not bytes), and a stride
//! of `0` marks a broadcast or size-1 axis where several logical positions
//! share a single element.
//!
//! ```text
//! shape   [2, 3, 4]
//! strides [12, 4, 1]   // row-major: stride[i] = product of dims[i+1..]
//! offset  0
//! ```
//!
//! The row-major (C-order) layout is the canonical "contiguous" one: the
//! innermost stride is `1` and each outer stride is the product of the
//! dimensions that follow it. [`Layout::contiguous`] produces it and
//! [`Layout::is_contiguous`] tests for it.

mod error;
mod shape;

pub use error::{LayoutError, LayoutResult};
pub use shape::Shape;

/// A view descriptor: a [`Shape`] plus the strides and buffer offset that map
/// its logical elements onto a flat buffer.
#[derive(Debug, Clone)]
pub struct Layout {
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
}

impl Layout {
    /// Builds the canonical row-major layout for `shape`, starting at offset 0.
    ///
    /// Returns [`LayoutError::Overflow`] if a stride does not fit in `usize`.
    pub fn contiguous(shape: Shape) -> LayoutResult<Self> {
        let strides = contiguous_strides(shape.dims())?;
        Ok(Self {
            shape,
            strides,
            offset: 0,
        })
    }

    /// The logical shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The stride of each axis, in elements.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The starting offset, in elements, into the underlying buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The number of axes; equal to [`Shape::rank`].
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// The total number of logical elements; equal to [`Shape::size`].
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Computes the buffer offset of the element at `indices`.
    ///
    /// `indices` must have one entry per axis, in the same order as
    /// [`Shape::dims`]. Returns [`LayoutError::BadIndexRank`] if the length
    /// differs, or [`LayoutError::IndexOutOfBounds`] if an index is not less
    /// than its axis's size.
    pub fn offset_of(&self, indices: &[usize]) -> LayoutResult<usize> {
        let rank = self.rank();
        if indices.len() != rank {
            return Err(LayoutError::BadIndexRank {
                expected: rank,
                actual: indices.len(),
            });
        }

        let dims = self.shape.dims();
        let mut off = self.offset;
        for (axis, (&idx, &dim)) in indices.iter().zip(dims).enumerate() {
            if idx >= dim {
                return Err(LayoutError::IndexOutOfBounds {
                    axis,
                    index: idx,
                    size: dim,
                });
            }
            // `idx < dim` and strides are bounded by the checked shape size,
            // so no overflow is possible here.
            off += idx * self.strides[axis];
        }
        Ok(off)
    }

    /// Yields the buffer offset of every logical element, in row-major order.
    ///
    /// The `i`-th yielded offset belongs to the element whose row-major linear
    /// index is `i`, so for a contiguous layout this is exactly `0..size`. The
    /// iterator borrows `self` and yields `self.size()` offsets.
    pub fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        let dims = self.shape.dims();
        let n = self.shape.size();

        (0..n).map(move |mut i| {
            let mut off = self.offset;
            for axis in (0..dims.len()).rev() {
                let dim = dims[axis];
                let idx = if dim == 0 { 0 } else { i % dim };
                off += idx * self.strides[axis];
                i /= dim.max(1);
            }
            off
        })
    }

    /// Whether this is the canonical row-major layout at offset 0.
    ///
    /// True only when `offset == 0` and the strides are exactly the row-major
    /// strides for the shape. Operations that need a linear memory mapping
    /// (such as a copy-free [`reshape`](Self::reshape)) rely on this.
    pub fn is_contiguous(&self) -> bool {
        self.offset == 0 && self.has_row_major_strides()
    }

    /// Swaps the axes at indices `a` and `b` (a transpose).
    ///
    /// Returns [`LayoutError::BadAxis`] if either index is out of bounds.
    pub fn transpose(&self, a: usize, b: usize) -> LayoutResult<Self> {
        let rank = self.rank();
        if a >= rank {
            return Err(LayoutError::BadAxis { axis: a, rank });
        }
        if b >= rank {
            return Err(LayoutError::BadAxis { axis: b, rank });
        }

        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.swap(a, b);
        strides.swap(a, b);

        Ok(Self {
            shape: Shape::new(dims)?,
            strides,
            offset: self.offset,
        })
    }

    /// Reorders axes according to the permutation `axes`, where `axes[i]` is
    /// the source axis that becomes output axis `i`. Pure view, no movement.
    pub fn permute(&self, axes: &[usize]) -> LayoutResult<Self> {
        let rank = self.rank();
        if axes.len() != rank {
            return Err(LayoutError::InvalidPermutation {
                axes: axes.to_vec(),
            });
        }
        let mut seen = vec![false; rank];
        for &ax in axes {
            if ax >= rank || seen[ax] {
                return Err(LayoutError::InvalidPermutation {
                    axes: axes.to_vec(),
                });
            }
            seen[ax] = true;
        }

        let dims = self.shape.dims();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        for &ax in axes {
            new_dims.push(dims[ax]);
            new_strides.push(self.strides[ax]);
        }

        Ok(Self {
            shape: Shape::new(new_dims)?,
            strides: new_strides,
            offset: self.offset,
        })
    }

    /// Slices `len` elements along `axis`, starting at `start`.
    ///
    /// Returns [`LayoutError::BadAxis`] if `axis` is out of bounds, or
    /// [`LayoutError::NarrowOutOfBounds`] if `start + len` exceeds the
    /// dimension's size. `len == 0` is allowed (an empty slice, including one
    /// starting exactly at the end of the dimension).
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> LayoutResult<Self> {
        let rank = self.rank();
        let &size = self
            .shape
            .dims()
            .get(axis)
            .ok_or(LayoutError::BadAxis { axis, rank })?;

        if start.checked_add(len).is_none_or(|end| end > size) {
            return Err(LayoutError::NarrowOutOfBounds { start, len, size });
        }

        let mut dims = self.shape.dims().to_vec();
        dims[axis] = len;

        let offset = start
            .checked_mul(self.strides[axis])
            .and_then(|o| self.offset.checked_add(o))
            .ok_or(LayoutError::Overflow {
                operation: "narrow offset",
            })?;

        Ok(Self {
            shape: Shape::new(dims)?,
            strides: self.strides.clone(),
            offset,
        })
    }

    /// Removes every axis whose dimension is 1.
    ///
    /// This never changes the memory mapping: a size-1 axis holds a single
    /// element, so dropping it (and its stride) is pure metadata. A scalar
    /// (rank 0) is returned unchanged.
    pub fn squeeze(&self) -> LayoutResult<Self> {
        let mut dims = Vec::with_capacity(self.rank());
        let mut strides = Vec::with_capacity(self.rank());
        for (&d, &s) in self.shape.dims().iter().zip(&self.strides) {
            if d != 1 {
                dims.push(d);
                strides.push(s);
            }
        }

        Ok(Self {
            shape: Shape::new(dims)?,
            strides,
            offset: self.offset,
        })
    }

    /// Removes the dimension at `axis`, which must have size 1.
    ///
    /// Returns [`LayoutError::BadAxis`] if `axis` is out of bounds, or
    /// [`LayoutError::NotSqueezable`] if that dimension is not of size 1.
    pub fn squeeze_axis(&self, axis: usize) -> LayoutResult<Self> {
        let rank = self.rank();
        let &size = self
            .shape
            .dims()
            .get(axis)
            .ok_or(LayoutError::BadAxis { axis, rank })?;
        if size != 1 {
            return Err(LayoutError::NotSqueezable { axis, size });
        }

        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.remove(axis);
        strides.remove(axis);

        Ok(Self {
            shape: Shape::new(dims)?,
            strides,
            offset: self.offset,
        })
    }

    /// Inserts a size-1 dimension at `axis`.
    ///
    /// `axis` may range from `0` to `rank` inclusive; the latter appends a
    /// trailing dimension. The new axis is given the stride it would have as a
    /// real dimension of that size, which keeps a contiguous layout contiguous
    /// and preserves broadcast (stride 0) axes. Returns
    /// [`LayoutError::BadAxis`] if `axis > rank`.
    pub fn unsqueeze(&self, axis: usize) -> LayoutResult<Self> {
        let rank = self.rank();
        if axis > rank {
            return Err(LayoutError::BadAxis { axis, rank });
        }

        let stride = if axis < rank {
            self.strides[axis]
                .checked_mul(self.shape.dims()[axis])
                .ok_or(LayoutError::Overflow {
                    operation: "stride calculation",
                })?
        } else {
            1
        };

        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.insert(axis, 1);
        strides.insert(axis, stride);

        Ok(Self {
            shape: Shape::new(dims)?,
            strides,
            offset: self.offset,
        })
    }

    /// Reshapes to `dims`, which must have the same total element count.
    ///
    /// Reshaping a row-major (contiguous-strides) layout is a pure view: the
    /// new strides are the row-major strides of the new shape and the offset
    /// is preserved. A non-row-major layout cannot be reshaped without a copy,
    /// so it returns [`LayoutError::NotContiguous`]; the tensor layer is then
    /// responsible for materializing the copy. Reshaping to the same shape is
    /// always a no-op, regardless of contiguity.
    ///
    /// Returns [`LayoutError::ReshapeSizeMismatch`] if the total element count
    /// changes.
    pub fn reshape(&self, dims: impl Into<Vec<usize>>) -> LayoutResult<Self> {
        let shape = Shape::new(dims)?;
        if shape.size() != self.shape.size() {
            return Err(LayoutError::ReshapeSizeMismatch {
                from: self.shape.size(),
                to: shape.size(),
            });
        }
        if shape == self.shape {
            return Ok(self.clone());
        }
        if !self.has_row_major_strides() {
            return Err(LayoutError::NotContiguous);
        }

        let strides = contiguous_strides(shape.dims())?;
        Ok(Self {
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// Stretches size-1 axes (via stride 0) to match `target`. `target` may
    /// have more leading axes than `self` (implicit size-1 padding), as in
    /// NumPy/PyTorch broadcasting.
    ///
    /// Returns [`LayoutError::BadBroadcast`] if the shapes are not
    /// broadcast-compatible.
    pub fn broadcast_to(&self, target: &[usize]) -> LayoutResult<Self> {
        let my_dims = self.shape.dims();
        if target.len() < my_dims.len() {
            return Err(LayoutError::BadBroadcast {
                from: my_dims.to_vec(),
                to: target.to_vec(),
            });
        }

        let pad = target.len() - my_dims.len();
        let mut strides = vec![0usize; target.len()];

        for i in 0..my_dims.len() {
            let dim = my_dims[i];
            let target_dim = target[pad + i];

            if dim == target_dim {
                strides[pad + i] = self.strides[i];
            } else if dim != 1 {
                return Err(LayoutError::BadBroadcast {
                    from: my_dims.to_vec(),
                    to: target.to_vec(),
                });
            }
            // dim == 1 and target_dim != 1: stride stays 0 (the broadcast).
        }

        Ok(Self {
            shape: Shape::new(target.to_vec())?,
            strides,
            offset: self.offset,
        })
    }

    /// Broadcasts `self` and `other` to their common shape and returns both.
    ///
    /// Axes are aligned from the right; each pair must match or one must be 1,
    /// following NumPy/PyTorch broadcasting rules. Returns
    /// [`LayoutError::Incompatible`] if no common shape exists.
    pub fn broadcast_pair(&self, other: &Self) -> LayoutResult<(Self, Self)> {
        let a = self.shape.dims();
        let b = other.shape.dims();
        let rank = a.len().max(b.len());

        // Number of implicit size-1 axes padded onto the front of each shape
        // to reach the common rank.
        let a_pad = rank - a.len();
        let b_pad = rank - b.len();

        let mut target = vec![0usize; rank];
        for i in 0..rank {
            let da = if i < a_pad { 1 } else { a[i - a_pad] };
            let db = if i < b_pad { 1 } else { b[i - b_pad] };

            target[i] = match (da, db) {
                (x, y) if x == y => x,
                (1, y) => y,
                (x, 1) => x,
                _ => {
                    return Err(LayoutError::Incompatible {
                        a: a.to_vec(),
                        b: b.to_vec(),
                    });
                }
            };
        }

        Ok((self.broadcast_to(&target)?, other.broadcast_to(&target)?))
    }

    /// Whether the strides are exactly the row-major strides for the shape.
    fn has_row_major_strides(&self) -> bool {
        contiguous_strides(self.shape.dims())
            .map(|strides| strides == self.strides)
            .unwrap_or(false)
    }
}

/// Computes the row-major (C-order) strides for `dims`: the innermost stride
/// is `1` and each outer stride is the product of the dimensions that follow
/// it.
fn contiguous_strides(dims: &[usize]) -> LayoutResult<Vec<usize>> {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len()).rev().skip(1) {
        strides[i] = strides[i + 1]
            .checked_mul(dims[i + 1])
            .ok_or(LayoutError::Overflow {
                operation: "stride calculation",
            })?;
    }
    Ok(strides)
}

#[cfg(test)]
mod tests;
