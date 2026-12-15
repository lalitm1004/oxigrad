//! Logical tensor dimensions.
//!
//! A [`Shape`] is an ordered list of dimension sizes along each axis. It
//! caches the total element count, computed with checked multiplication so
//! that overflow is reported as an error rather than silently wrapping.

use super::TensorError;

/// The dimensions of a tensor, together with the cached total element count.
pub struct Shape {
    dims: Vec<usize>,
    num_elements: usize,
}

impl Shape {
    /// Constructs a shape from a list of dimension sizes.
    ///
    /// The total element count is the product of the dimensions, computed with
    /// checked multiplication. Returns an error on overflow.
    pub fn new(dims: impl Into<Vec<usize>>) -> Result<Self, TensorError> {
        let dims = dims.into();
        let num_elements = dims.iter().try_fold(1_usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or(TensorError::Overflow {
                operation: "number of elements calculation",
            })
        })?;

        Ok(Self { dims, num_elements })
    }

    /// Returns the dimension sizes along each axis.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns the total number of elements (the product of the dimensions).
    pub fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Returns `true` if this is a zero-dimensional (scalar) shape.
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns `true` if any dimension is zero (i.e. the tensor holds no elements).
    pub fn is_empty(&self) -> bool {
        self.dims.contains(&0)
    }
}

impl TryFrom<&[usize]> for Shape {
    type Error = TensorError;

    fn try_from(dims: &[usize]) -> Result<Self, Self::Error> {
        Self::new(dims.to_vec())
    }
}

impl TryFrom<Vec<usize>> for Shape {
    type Error = TensorError;

    fn try_from(dims: Vec<usize>) -> Result<Self, Self::Error> {
        Self::new(dims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_returns_dimensions() {
        let shape = Shape {
            dims: vec![2, 3, 4],
            num_elements: 24,
        };

        assert_eq!(shape.dims(), &[2, 3, 4]);
    }

    #[test]
    fn rank_returns_number_of_dimensions() {
        let shape = Shape {
            dims: vec![2, 3, 4],
            num_elements: 24,
        };

        assert_eq!(shape.rank(), 3);
    }

    #[test]
    fn scalar_has_zero_rank() {
        let shape = Shape {
            dims: vec![],
            num_elements: 1,
        };

        assert_eq!(shape.rank(), 0);
        assert!(shape.is_scalar());
    }

    #[test]
    fn num_elements_returns_product_of_dimensions() {
        let shape = Shape {
            dims: vec![2, 3, 4],
            num_elements: 24,
        };

        assert_eq!(shape.num_elements(), 24);
    }

    #[test]
    fn num_elements_returns_single_dimension() {
        let shape = Shape {
            dims: vec![5],
            num_elements: 5,
        };

        assert_eq!(shape.num_elements(), 5);
    }

    #[test]
    fn scalar_has_one_element() {
        let shape = Shape {
            dims: vec![],
            num_elements: 1,
        };

        assert_eq!(shape.num_elements(), 1);
    }

    #[test]
    fn zero_dimension_produces_zero_elements() {
        let shape = Shape {
            dims: vec![2, 0, 3],
            num_elements: 0,
        };

        assert_eq!(shape.num_elements(), 0);
        assert!(shape.is_empty());
    }

    #[test]
    fn num_elements_allows_usize_max() {
        let shape = Shape::new(vec![usize::MAX]).unwrap();

        assert_eq!(shape.num_elements(), usize::MAX);
    }

    #[test]
    fn num_elements_allows_exact_usize_max_product() {
        let shape = Shape::new(vec![usize::MAX, 1]).unwrap();

        assert_eq!(shape.num_elements(), usize::MAX);
    }

    #[test]
    fn new_rejects_overflow_at_construction() {
        let result = Shape::new(vec![usize::MAX, 2]);

        assert!(matches!(
            result,
            Err(TensorError::Overflow {
                operation: "number of elements calculation",
            })
        ));
    }

    #[test]
    fn new_rejects_overflow_from_many_dimensions() {
        let big = usize::MAX / 2 + 1;
        let result = Shape::new(vec![2, big, 2]);

        assert!(matches!(
            result,
            Err(TensorError::Overflow {
                operation: "number of elements calculation",
            })
        ));
    }

    #[test]
    fn new_rejects_overflow_after_large_prefix() {
        let result = Shape::new(vec![2, usize::MAX, 2]);

        assert!(matches!(
            result,
            Err(TensorError::Overflow {
                operation: "number of elements calculation",
            })
        ));
    }

    #[test]
    fn zero_dimension_after_overflow_is_still_rejected() {
        // Product order is left to right, so the overflow on usize::MAX * 2
        // is detected before the trailing zero dimension would yield 0.
        let result = Shape::new(vec![usize::MAX, 2, 0]);

        assert!(matches!(
            result,
            Err(TensorError::Overflow {
                operation: "number of elements calculation",
            })
        ));
    }

    #[test]
    fn zero_dimension_before_overflow_produces_a_valid_shape() {
        // The zero factor yields 0 before the overflowing product is reached.
        let shape = Shape::new(vec![0, usize::MAX, 2]).unwrap();

        assert_eq!(shape.num_elements(), 0);
    }

    #[test]
    fn new_accepts_owned_and_borrowed_dimensions() {
        let from_vec = Shape::new(vec![2, 3]).unwrap();
        let from_slice = Shape::try_from(&[2_usize, 3][..]).unwrap();
        let from_owned = Shape::try_from(vec![2_usize, 3]).unwrap();

        assert_eq!(from_vec.dims(), &[2, 3]);
        assert_eq!(from_slice.dims(), &[2, 3]);
        assert_eq!(from_owned.dims(), &[2, 3]);
    }

    #[test]
    fn try_from_rejects_overflow() {
        assert!(matches!(
            Shape::try_from(&[usize::MAX, 2][..]),
            Err(TensorError::Overflow { .. })
        ));
        assert!(matches!(
            Shape::try_from(vec![usize::MAX, 2]),
            Err(TensorError::Overflow { .. })
        ));
    }

    #[test]
    fn is_empty_returns_false_for_nonzero_dimensions() {
        let shape = Shape {
            dims: vec![2, 3, 4],
            num_elements: 24,
        };

        assert!(!shape.is_empty());
    }

    #[test]
    fn is_empty_returns_true_for_zero_dimension() {
        let shape = Shape {
            dims: vec![2, 0, 4],
            num_elements: 0,
        };

        assert!(shape.is_empty());
    }

    #[test]
    fn scalar_is_not_empty() {
        let shape = Shape {
            dims: vec![],
            num_elements: 1,
        };

        assert!(shape.is_scalar());
        assert!(!shape.is_empty());
    }

    #[test]
    fn zero_dimension_at_any_position_is_empty() {
        for dims in [vec![0, 2, 3], vec![2, 0, 3], vec![2, 3, 0]] {
            let shape = Shape::new(dims).unwrap();

            assert!(shape.is_empty());
            assert_eq!(shape.num_elements(), 0);
        }
    }
}
