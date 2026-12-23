//! Tests for the [`Layout`] type and its view operations.

use crate::layout::{Layout, LayoutError, Shape};

/// A contiguous layout built from `dims`.
fn layout(dims: &[usize]) -> Layout {
    Layout::contiguous(Shape::new(dims.to_vec()).unwrap()).unwrap()
}

#[test]
fn contiguous_strides() {
    let l = layout(&[2, 3, 4]);
    assert_eq!(l.shape().dims(), &[2, 3, 4]);
    assert_eq!(l.strides(), &[12, 4, 1]);
    assert_eq!(l.offset(), 0);
    assert!(l.is_contiguous());
}

#[test]
fn contiguous_scalar_and_rank1() {
    let scalar = layout(&[]);
    assert_eq!(scalar.strides(), &[] as &[usize]);
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.size(), 1);
    assert!(scalar.is_contiguous());

    let vec = layout(&[5]);
    assert_eq!(vec.strides(), &[1]);
    assert!(vec.is_contiguous());
}

#[test]
fn accessors() {
    let l = layout(&[2, 3, 4]);
    assert_eq!(l.rank(), 3);
    assert_eq!(l.size(), 24);
    assert_eq!(l.shape().dims(), &[2, 3, 4]);
}

#[test]
fn transpose_swaps_axes() {
    let l = layout(&[2, 3, 4]).transpose(0, 2).unwrap();
    assert_eq!(l.shape().dims(), &[4, 3, 2]);
    assert_eq!(l.strides(), &[1, 4, 12]);
    assert!(!l.is_contiguous());
}

#[test]
fn transpose_twice_is_identity() {
    let l = layout(&[2, 3, 4]);
    let t = l.transpose(0, 2).unwrap().transpose(0, 2).unwrap();
    assert_eq!(t.shape(), l.shape());
    assert_eq!(t.strides(), l.strides());
    assert_eq!(t.offset(), l.offset());
}

#[test]
fn transpose_bad_axis() {
    let l = layout(&[2, 3]);
    assert_eq!(
        l.transpose(0, 2).unwrap_err(),
        LayoutError::BadAxis { axis: 2, rank: 2 }
    );
    assert_eq!(
        l.transpose(3, 0).unwrap_err(),
        LayoutError::BadAxis { axis: 3, rank: 2 }
    );
}

#[test]
fn narrow_updates_offset_and_shape() {
    let l = layout(&[10]);
    let n = l.narrow(0, 3, 4).unwrap();
    assert_eq!(n.shape().dims(), &[4]);
    assert_eq!(n.strides(), &[1]);
    assert_eq!(n.offset(), 3);
    assert!(!n.is_contiguous()); // offset != 0
}

#[test]
fn narrow_2d() {
    let l = layout(&[3, 4]);
    let n = l.narrow(0, 1, 2).unwrap();
    assert_eq!(n.shape().dims(), &[2, 4]);
    assert_eq!(n.strides(), &[4, 1]);
    assert_eq!(n.offset(), 4);
}

#[test]
fn narrow_at_end_is_empty() {
    let l = layout(&[5]);
    let n = l.narrow(0, 5, 0).unwrap();
    assert_eq!(n.shape().dims(), &[0]);
    assert_eq!(n.size(), 0);
}

#[test]
fn narrow_errors() {
    let l = layout(&[3, 4]);
    assert_eq!(
        l.narrow(0, 2, 2).unwrap_err(),
        LayoutError::NarrowOutOfBounds {
            start: 2,
            len: 2,
            size: 3,
        }
    );
    assert_eq!(
        l.narrow(5, 0, 1).unwrap_err(),
        LayoutError::BadAxis { axis: 5, rank: 2 }
    );
}

#[test]
fn broadcast_to_pads_and_broadcasts() {
    let l = layout(&[3]);
    let b = l.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(b.shape().dims(), &[2, 3]);
    assert_eq!(b.strides(), &[0, 1]);
}

#[test]
fn broadcast_to_expands_size1() {
    let l = layout(&[1, 3]);
    let b = l.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(b.shape().dims(), &[2, 3]);
    assert_eq!(b.strides(), &[0, 1]);
}

#[test]
fn broadcast_to_incompatible() {
    assert_eq!(
        layout(&[2, 3]).broadcast_to(&[4, 3]).unwrap_err(),
        LayoutError::BadBroadcast {
            from: vec![2, 3],
            to: vec![4, 3],
        }
    );
    assert_eq!(
        layout(&[2, 3]).broadcast_to(&[3]).unwrap_err(),
        LayoutError::BadBroadcast {
            from: vec![2, 3],
            to: vec![3],
        }
    );
}

#[test]
fn broadcast_pair_common_shape() {
    let (a, b) = layout(&[2, 1]).broadcast_pair(&layout(&[3])).unwrap();
    assert_eq!(a.shape().dims(), &[2, 3]);
    assert_eq!(b.shape().dims(), &[2, 3]);
    assert_eq!(a.strides(), &[1, 0]);
    assert_eq!(b.strides(), &[0, 1]);
}

#[test]
fn broadcast_pair_incompatible() {
    assert_eq!(
        layout(&[2, 3])
            .broadcast_pair(&layout(&[4, 3]))
            .unwrap_err(),
        LayoutError::Incompatible {
            a: vec![2, 3],
            b: vec![4, 3],
        }
    );
}

#[test]
fn squeeze_removes_size1_dims() {
    let l = layout(&[1, 3, 1, 4]);
    let s = l.squeeze().unwrap();
    assert_eq!(s.shape().dims(), &[3, 4]);
    assert_eq!(s.strides(), &[4, 1]);
}

#[test]
fn squeeze_scalar_unchanged() {
    let l = layout(&[]);
    let s = l.squeeze().unwrap();
    assert_eq!(s.shape().dims(), &[] as &[usize]);
    assert_eq!(s.strides(), &[] as &[usize]);
}

#[test]
fn squeeze_axis() {
    let l = layout(&[1, 3, 4]);
    let s = l.squeeze_axis(0).unwrap();
    assert_eq!(s.shape().dims(), &[3, 4]);
    assert_eq!(s.strides(), &[4, 1]);
}

#[test]
fn squeeze_axis_not_size1() {
    assert_eq!(
        layout(&[2, 3]).squeeze_axis(0).unwrap_err(),
        LayoutError::NotSqueezable { axis: 0, size: 2 }
    );
}

#[test]
fn squeeze_axis_bad_axis() {
    assert_eq!(
        layout(&[1, 3]).squeeze_axis(2).unwrap_err(),
        LayoutError::BadAxis { axis: 2, rank: 2 }
    );
}

#[test]
fn unsqueeze_at_front_middle_end() {
    let l = layout(&[2, 3]); // strides [3, 1]

    let front = l.unsqueeze(0).unwrap();
    assert_eq!(front.shape().dims(), &[1, 2, 3]);
    assert_eq!(front.strides(), &[6, 3, 1]);
    assert!(front.is_contiguous());

    let middle = l.unsqueeze(1).unwrap();
    assert_eq!(middle.shape().dims(), &[2, 1, 3]);
    assert_eq!(middle.strides(), &[3, 3, 1]);
    assert!(middle.is_contiguous());

    let end = l.unsqueeze(2).unwrap();
    assert_eq!(end.shape().dims(), &[2, 3, 1]);
    assert_eq!(end.strides(), &[3, 1, 1]);
    assert!(end.is_contiguous());
}

#[test]
fn unsqueeze_scalar() {
    let l = layout(&[]);
    let u = l.unsqueeze(0).unwrap();
    assert_eq!(u.shape().dims(), &[1]);
    assert_eq!(u.strides(), &[1]);
}

#[test]
fn unsqueeze_bad_axis() {
    assert_eq!(
        layout(&[2, 3]).unsqueeze(3).unwrap_err(),
        LayoutError::BadAxis { axis: 3, rank: 2 }
    );
}

#[test]
fn reshape_contiguous() {
    let l = layout(&[6]);
    let r = l.reshape([2, 3]).unwrap();
    assert_eq!(r.shape().dims(), &[2, 3]);
    assert_eq!(r.strides(), &[3, 1]);
    assert_eq!(r.offset(), 0);
}

#[test]
fn reshape_size_mismatch() {
    assert_eq!(
        layout(&[6]).reshape([3, 3]).unwrap_err(),
        LayoutError::ReshapeSizeMismatch { from: 6, to: 9 }
    );
}

#[test]
fn reshape_non_contiguous_fails() {
    let l = layout(&[2, 3]).transpose(0, 1).unwrap(); // strides [1, 3]
    assert_eq!(l.reshape([6]).unwrap_err(), LayoutError::NotContiguous);
}

#[test]
fn reshape_same_shape_is_noop() {
    let l = layout(&[2, 3]).transpose(0, 1).unwrap();
    let r = l.reshape([3, 2]).unwrap(); // the transposed shape
    assert_eq!(r.shape(), l.shape());
    assert_eq!(r.strides(), l.strides());
}

#[test]
fn offset_of_row_major() {
    let l = layout(&[2, 3]);
    assert_eq!(l.offset_of(&[0, 0]).unwrap(), 0);
    assert_eq!(l.offset_of(&[0, 2]).unwrap(), 2);
    assert_eq!(l.offset_of(&[1, 0]).unwrap(), 3);
    assert_eq!(l.offset_of(&[1, 2]).unwrap(), 5);
}

#[test]
fn offset_of_scalar() {
    assert_eq!(layout(&[]).offset_of(&[]).unwrap(), 0);
}

#[test]
fn offset_of_transposed() {
    // shape [3, 2], strides [1, 3]
    let l = layout(&[2, 3]).transpose(0, 1).unwrap();
    assert_eq!(l.offset_of(&[1, 0]).unwrap(), 1);
    assert_eq!(l.offset_of(&[0, 1]).unwrap(), 3);
}

#[test]
fn offset_of_respects_offset() {
    let l = layout(&[5]).narrow(0, 2, 3).unwrap(); // offset 2
    assert_eq!(l.offset_of(&[0]).unwrap(), 2);
    assert_eq!(l.offset_of(&[2]).unwrap(), 4);
}

#[test]
fn offset_of_bad_rank() {
    assert_eq!(
        layout(&[2, 3]).offset_of(&[1]).unwrap_err(),
        LayoutError::BadIndexRank {
            expected: 2,
            actual: 1,
        }
    );
    assert_eq!(
        layout(&[2, 3]).offset_of(&[1, 2, 3]).unwrap_err(),
        LayoutError::BadIndexRank {
            expected: 2,
            actual: 3,
        }
    );
}

#[test]
fn offset_of_index_out_of_bounds() {
    assert_eq!(
        layout(&[2, 3]).offset_of(&[2, 0]).unwrap_err(),
        LayoutError::IndexOutOfBounds {
            axis: 0,
            index: 2,
            size: 2,
        }
    );
    assert_eq!(
        layout(&[2, 3]).offset_of(&[0, 3]).unwrap_err(),
        LayoutError::IndexOutOfBounds {
            axis: 1,
            index: 3,
            size: 3,
        }
    );
}

#[test]
fn offsets_row_major() {
    assert_eq!(
        layout(&[2, 3]).offsets().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn offsets_transposed() {
    // shape [3, 2], strides [1, 3]: the innermost axis advances by 3.
    let l = layout(&[2, 3]).transpose(0, 1).unwrap();
    assert_eq!(l.offsets().collect::<Vec<_>>(), vec![0, 3, 1, 4, 2, 5]);
}

#[test]
fn offsets_scalar_and_empty() {
    assert_eq!(layout(&[]).offsets().collect::<Vec<_>>(), vec![0]);
    assert_eq!(
        layout(&[0]).offsets().collect::<Vec<_>>(),
        Vec::<usize>::new()
    );
    assert_eq!(
        layout(&[3, 0]).offsets().collect::<Vec<_>>(),
        Vec::<usize>::new()
    );
}

#[test]
fn offsets_respects_offset() {
    let l = layout(&[5]).narrow(0, 2, 3).unwrap(); // offset 2
    assert_eq!(l.offsets().collect::<Vec<_>>(), vec![2, 3, 4]);
}

mod prop {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn contiguous_is_always_contiguous(dims in vec(0usize..8, 0..4)) {
            let l = Layout::contiguous(Shape::new(dims).unwrap()).unwrap();
            prop_assert!(l.is_contiguous());
            prop_assert_eq!(l.offset(), 0);
        }

        #[test]
        fn reshape_flat_roundtrip(dims in vec(0usize..8, 0..4)) {
            let l = Layout::contiguous(Shape::new(dims.clone()).unwrap()).unwrap();
            let flat = l.reshape([l.size()]).unwrap();
            prop_assert_eq!(flat.strides(), &[1]);
            prop_assert!(flat.is_contiguous());

            let back = flat.reshape(dims).unwrap();
            prop_assert_eq!(back.shape(), l.shape());
            prop_assert_eq!(back.strides(), l.strides());
        }

        #[test]
        fn offsets_of_contiguous_is_linear(dims in vec(0usize..8, 0..4)) {
            let l = Layout::contiguous(Shape::new(dims).unwrap()).unwrap();
            let expected: Vec<usize> = (0..l.size()).collect();
            prop_assert_eq!(l.offsets().collect::<Vec<_>>(), expected);
        }
    }
}
