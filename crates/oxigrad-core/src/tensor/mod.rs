//! N-dimensional tensors with row-major (C-contiguous) storage.
//!
//! A [`Tensor`] owns its element storage and describes how to interpret it
//! via a [`Shape`] (the logical dimensions) and a precomputed set of strides
//! (the linear distance between adjacent elements along each axis).
//!
//! Storage is always contiguous, and strides are computed in row-major order:
//! the last dimension varies fastest. Indexing is bounds-checked and returns a
//! [`Result`] rather than panicking, so callers decide how to handle invalid
//! access.

mod error;
mod shape;

pub use error::TensorError;
pub use shape::Shape;

/// An n-dimensional array of elements of type `T`.
///
/// The element type is deliberately unconstrained: any type can be stored and
/// indexed. Numeric operations are layered on top via trait bounds (see
/// [`crate::dtype`]), so `Tensor` itself only manages storage and layout.
pub struct Tensor<T> {
    data: Vec<T>,
    shape: Shape,
    strides: Vec<usize>,
}

// TODO: expose unsafe unchecked variants for performance gain

impl<T> Tensor<T> {
    /// Constructs a tensor from flat, row-major data and a shape.
    ///
    /// Returns an error if the data length does not match the shape's element
    /// count, or if stride computation overflows.
    pub fn new(data: impl Into<Vec<T>>, shape: impl Into<Shape>) -> Result<Self, TensorError> {
        let data = data.into();
        let shape = shape.into();

        let expected = shape.num_elements();
        let actual = data.len();

        if actual != expected {
            return Err(TensorError::DataSizeMismatch { expected, actual });
        }

        let strides = calculate_strides(&shape)?;

        Ok(Self {
            data,
            shape,
            strides,
        })
    }

    /// Returns the tensor's logical dimensions.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the row-major strides: the linear distance between adjacent
    /// elements along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Returns the total number of elements.
    pub fn num_elements(&self) -> usize {
        self.data.len()
    }

    /// Returns the underlying flat storage as an immutable slice.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Returns the underlying flat storage as a mutable slice.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Computes the flat storage offset for a multi-dimensional index.
    ///
    /// Returns an error if the index rank does not match the tensor's rank, or
    /// if any index is out of bounds for its dimension.
    pub fn offset(&self, indices: &[usize]) -> Result<usize, TensorError> {
        if indices.len() != self.rank() {
            return Err(TensorError::InvalidIndexRank {
                expected: self.rank(),
                actual: indices.len(),
            });
        }

        let mut offset = 0_usize;

        for (i, &index) in indices.iter().enumerate() {
            let size = self.shape.dims()[i];

            if index >= size {
                return Err(TensorError::IndexOutOfBounds {
                    dimension: i,
                    index,
                    size,
                });
            }

            let contribution = index
                .checked_mul(self.strides[i])
                .ok_or(TensorError::Overflow {
                    operation: "offset multiplication",
                })?;

            offset = offset
                .checked_add(contribution)
                .ok_or(TensorError::Overflow {
                    operation: "offset addition",
                })?;
        }

        Ok(offset)
    }

    /// Returns a reference to the element at the given multi-dimensional index.
    pub fn get(&self, indices: &[usize]) -> Result<&T, TensorError> {
        let offset = self.offset(indices)?;

        self.data
            .get(offset)
            .ok_or(TensorError::InvalidStorageOffset {
                offset,
                data_len: self.data.len(),
            })
    }

    /// Returns a mutable reference to the element at the given multi-dimensional index.
    pub fn get_mut(&mut self, indices: &[usize]) -> Result<&mut T, TensorError> {
        let offset = self.offset(indices)?;

        let data_len = self.data.len();

        self.data
            .get_mut(offset)
            .ok_or(TensorError::InvalidStorageOffset { offset, data_len })
    }
}

/// Computes row-major strides for a shape: the last dimension strides by 1,
/// and each earlier dimension strides by the product of the following ones.
fn calculate_strides(shape: &Shape) -> Result<Vec<usize>, TensorError> {
    let dims = shape.dims();
    let n = dims.len();

    let mut strides = vec![1_usize; n];

    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1]
            .checked_mul(dims[i + 1])
            .ok_or(TensorError::Overflow {
                operation: "stride calculation",
            })?;
    }

    Ok(strides)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(dims: &[usize]) -> Shape {
        Shape::new(dims.to_vec()).unwrap()
    }

    // Construction

    #[test]
    fn new_creates_tensor_with_correct_metadata() {
        let tensor = Tensor::new(vec![1, 2, 3, 4, 5, 6], shape(&[2, 3])).unwrap();

        assert_eq!(tensor.data(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.strides(), &[3, 1]);
        assert_eq!(tensor.rank(), 2);
        assert_eq!(tensor.num_elements(), 6);
    }

    #[test]
    fn new_rejects_data_size_mismatch() {
        let result = Tensor::new(vec![1, 2, 3], shape(&[2, 2]));

        assert!(matches!(
            result,
            Err(TensorError::DataSizeMismatch {
                expected: 4,
                actual: 3,
            })
        ));
    }

    #[test]
    fn new_supports_scalar_tensor() {
        let tensor = Tensor::new(vec![42], shape(&[])).unwrap();

        assert_eq!(tensor.data(), &[42]);
        assert_eq!(tensor.rank(), 0);
        assert_eq!(tensor.num_elements(), 1);
        assert_eq!(tensor.strides(), &[]);
    }

    #[test]
    fn new_supports_zero_sized_tensor() {
        let tensor = Tensor::<i32>::new(vec![], shape(&[2, 0, 3])).unwrap();

        assert!(tensor.data().is_empty());
        assert_eq!(tensor.shape().dims(), &[2, 0, 3]);
        assert_eq!(tensor.strides(), &[0, 3, 1]);
        assert_eq!(tensor.num_elements(), 0);
    }

    // Strides

    #[test]
    fn strides_are_calculated_for_one_dimension() {
        let tensor = Tensor::new(vec![1, 2, 3], shape(&[3])).unwrap();

        assert_eq!(tensor.strides(), &[1]);
    }

    #[test]
    fn strides_are_calculated_for_three_dimensions() {
        let tensor = Tensor::new((0..24).collect::<Vec<_>>(), shape(&[2, 3, 4])).unwrap();

        assert_eq!(tensor.strides(), &[12, 4, 1]);
    }

    #[test]
    fn strides_are_calculated_for_four_dimensions() {
        let tensor = Tensor::new((0..120).collect::<Vec<_>>(), shape(&[2, 3, 4, 5])).unwrap();

        assert_eq!(tensor.strides(), &[60, 20, 5, 1]);
    }

    // Accessors

    #[test]
    fn data_returns_tensor_storage() {
        let tensor = Tensor::new(vec![10, 20, 30], shape(&[3])).unwrap();

        assert_eq!(tensor.data(), &[10, 20, 30]);
    }

    #[test]
    fn data_mut_allows_modifying_storage() {
        let mut tensor = Tensor::new(vec![1, 2, 3], shape(&[3])).unwrap();

        tensor.data_mut()[1] = 99;

        assert_eq!(tensor.data(), &[1, 99, 3]);
    }

    // Offset calculation

    #[test]
    fn offset_calculates_one_dimensional_index() {
        let tensor = Tensor::new(vec![10, 20, 30], shape(&[3])).unwrap();

        assert_eq!(tensor.offset(&[0]).unwrap(), 0);
        assert_eq!(tensor.offset(&[1]).unwrap(), 1);
        assert_eq!(tensor.offset(&[2]).unwrap(), 2);
    }

    #[test]
    fn offset_calculates_two_dimensional_index() {
        let tensor = Tensor::new((0..6).collect::<Vec<_>>(), shape(&[2, 3])).unwrap();

        assert_eq!(tensor.offset(&[0, 0]).unwrap(), 0);
        assert_eq!(tensor.offset(&[0, 2]).unwrap(), 2);
        assert_eq!(tensor.offset(&[1, 0]).unwrap(), 3);
        assert_eq!(tensor.offset(&[1, 2]).unwrap(), 5);
    }

    #[test]
    fn offset_calculates_three_dimensional_index() {
        let tensor = Tensor::new((0..24).collect::<Vec<_>>(), shape(&[2, 3, 4])).unwrap();

        assert_eq!(tensor.offset(&[0, 0, 0]).unwrap(), 0);
        assert_eq!(tensor.offset(&[0, 1, 2]).unwrap(), 6);
        assert_eq!(tensor.offset(&[1, 0, 0]).unwrap(), 12);
        assert_eq!(tensor.offset(&[1, 2, 3]).unwrap(), 23);
    }

    #[test]
    fn offset_rejects_invalid_index_rank() {
        let tensor = Tensor::new(vec![1, 2, 3, 4], shape(&[2, 2])).unwrap();

        assert!(matches!(
            tensor.offset(&[0]),
            Err(TensorError::InvalidIndexRank {
                expected: 2,
                actual: 1,
            })
        ));

        assert!(matches!(
            tensor.offset(&[0, 0, 0]),
            Err(TensorError::InvalidIndexRank {
                expected: 2,
                actual: 3,
            })
        ));
    }

    #[test]
    fn offset_rejects_out_of_bounds_index() {
        let tensor = Tensor::new(vec![1, 2, 3, 4, 5, 6], shape(&[2, 3])).unwrap();

        assert!(matches!(
            tensor.offset(&[2, 0]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 0,
                index: 2,
                size: 2,
            })
        ));

        assert!(matches!(
            tensor.offset(&[0, 3]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 1,
                index: 3,
                size: 3,
            })
        ));
    }

    // Element access

    #[test]
    fn get_returns_element_at_index() {
        let tensor = Tensor::new(vec![10, 20, 30, 40, 50, 60], shape(&[2, 3])).unwrap();

        assert_eq!(*tensor.get(&[0, 0]).unwrap(), 10);
        assert_eq!(*tensor.get(&[0, 2]).unwrap(), 30);
        assert_eq!(*tensor.get(&[1, 0]).unwrap(), 40);
        assert_eq!(*tensor.get(&[1, 2]).unwrap(), 60);
    }

    #[test]
    fn get_mut_modifies_element_at_index() {
        let mut tensor = Tensor::new(vec![10, 20, 30, 40], shape(&[2, 2])).unwrap();

        *tensor.get_mut(&[1, 0]).unwrap() = 99;

        assert_eq!(tensor.data(), &[10, 20, 99, 40]);
        assert_eq!(*tensor.get(&[1, 0]).unwrap(), 99);
    }

    #[test]
    fn get_supports_scalar_tensor() {
        let tensor = Tensor::new(vec![42], shape(&[])).unwrap();

        assert_eq!(*tensor.get(&[]).unwrap(), 42);
    }

    #[test]
    fn get_rejects_access_to_empty_tensor() {
        let tensor = Tensor::<i32>::new(vec![], shape(&[2, 0])).unwrap();

        assert!(matches!(
            tensor.get(&[0, 0]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 1,
                index: 0,
                size: 0,
            })
        ));
    }

    // Overflow safety

    #[test]
    fn calculate_strides_rejects_overflow() {
        let shape = Shape::new(vec![0, usize::MAX, 2]).unwrap();

        assert!(matches!(
            calculate_strides(&shape),
            Err(TensorError::Overflow {
                operation: "stride calculation",
            })
        ));
    }

    #[test]
    fn new_rejects_stride_overflow_with_zero_dimension() {
        // num_elements is 0 because of the leading zero dimension, but stride
        // calculation overflows on the trailing dimensions.
        let shape = Shape::new(vec![0, usize::MAX, 2]).unwrap();
        let result = Tensor::<i32>::new(vec![], shape);

        assert!(matches!(
            result,
            Err(TensorError::Overflow {
                operation: "stride calculation",
            })
        ));
    }

    // Additional behavioral coverage

    #[test]
    fn new_rejects_data_longer_than_shape() {
        let result = Tensor::new(vec![1, 2, 3, 4, 5], shape(&[2, 2]));

        assert!(matches!(
            result,
            Err(TensorError::DataSizeMismatch {
                expected: 4,
                actual: 5,
            })
        ));
    }

    #[test]
    fn new_rejects_empty_data_for_scalar_shape() {
        let result = Tensor::<i32>::new(vec![], shape(&[]));

        assert!(matches!(
            result,
            Err(TensorError::DataSizeMismatch {
                expected: 1,
                actual: 0,
            })
        ));
    }

    #[test]
    fn offset_rejects_index_at_exact_dimension_boundary() {
        let tensor = Tensor::new(vec![0; 6], shape(&[2, 3])).unwrap();

        assert!(matches!(
            tensor.offset(&[0, 3]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 1,
                index: 3,
                size: 3,
            })
        ));
    }

    #[test]
    fn offset_reports_first_out_of_bounds_dimension() {
        let tensor = Tensor::new(vec![0; 6], shape(&[2, 3])).unwrap();

        assert!(matches!(
            tensor.offset(&[5, 5]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 0,
                index: 5,
                size: 2,
            })
        ));
    }

    #[test]
    fn offset_rejects_extra_indices_on_scalar() {
        let tensor = Tensor::new(vec![42], shape(&[])).unwrap();

        assert!(matches!(
            tensor.offset(&[0]),
            Err(TensorError::InvalidIndexRank {
                expected: 0,
                actual: 1,
            })
        ));
    }

    #[test]
    fn offset_works_for_four_dimensional_tensor() {
        let tensor = Tensor::new(vec![0; 120], shape(&[2, 3, 4, 5])).unwrap();

        assert_eq!(tensor.offset(&[0, 0, 0, 0]).unwrap(), 0);
        assert_eq!(tensor.offset(&[1, 2, 3, 4]).unwrap(), 119);
        assert_eq!(tensor.offset(&[1, 0, 0, 0]).unwrap(), 60);
        assert_eq!(tensor.offset(&[0, 2, 1, 3]).unwrap(), 2 * 20 + 5 + 3);
    }

    #[test]
    fn get_propagates_rank_and_bounds_errors() {
        let tensor = Tensor::new(vec![1, 2, 3, 4], shape(&[2, 2])).unwrap();

        assert!(matches!(
            tensor.get(&[0]),
            Err(TensorError::InvalidIndexRank { .. })
        ));
        assert!(matches!(
            tensor.get(&[2, 0]),
            Err(TensorError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn get_mut_propagates_rank_and_bounds_errors() {
        let mut tensor = Tensor::new(vec![1, 2, 3, 4], shape(&[2, 2])).unwrap();

        assert!(matches!(
            tensor.get_mut(&[0]),
            Err(TensorError::InvalidIndexRank { .. })
        ));
        assert!(matches!(
            tensor.get_mut(&[0, 2]),
            Err(TensorError::IndexOutOfBounds { .. })
        ));
        assert_eq!(tensor.data(), &[1, 2, 3, 4]);
    }

    #[test]
    fn get_mut_rejects_access_to_empty_tensor() {
        let mut tensor = Tensor::<i32>::new(vec![], shape(&[2, 0])).unwrap();

        assert!(matches!(
            tensor.get_mut(&[0, 0]),
            Err(TensorError::IndexOutOfBounds {
                dimension: 1,
                index: 0,
                size: 0,
            })
        ));
    }

    #[test]
    fn new_supports_leading_zero_dimension() {
        let tensor = Tensor::<i32>::new(vec![], shape(&[0, 2, 3])).unwrap();

        assert_eq!(tensor.rank(), 3);
        assert_eq!(tensor.num_elements(), 0);
        assert_eq!(tensor.strides(), &[6, 3, 1]);
    }
}
