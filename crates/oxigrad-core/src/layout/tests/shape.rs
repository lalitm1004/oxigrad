//! Tests for the [`Shape`] type.

use crate::layout::{LayoutError, Shape};

#[test]
fn new_computes_size() {
    assert_eq!(Shape::new(Vec::<usize>::new()).unwrap().size(), 1);
    assert_eq!(Shape::new([2, 3, 4]).unwrap().size(), 24);
    assert_eq!(Shape::new([0, 3]).unwrap().size(), 0);
}

#[test]
fn accessors() {
    let s = Shape::new([2, 3, 4]).unwrap();
    assert_eq!(s.dims(), &[2, 3, 4]);
    assert_eq!(s.rank(), 3);
    assert_eq!(s.size(), 24);
    assert!(!s.is_scalar());
}

#[test]
fn scalar() {
    let s = Shape::new(Vec::<usize>::new()).unwrap();
    assert!(s.is_scalar());
    assert_eq!(s.rank(), 0);
    assert_eq!(s.size(), 1);
    assert_eq!(s.dims(), &[] as &[usize]);
}

#[test]
fn overflow_is_an_error() {
    assert_eq!(
        Shape::new([usize::MAX, 2]).unwrap_err(),
        LayoutError::Overflow {
            operation: "shape size calculation",
        }
    );
}

#[test]
fn equality() {
    assert_eq!(Shape::new([2, 3]).unwrap(), Shape::new([2, 3]).unwrap());
    assert_ne!(Shape::new([2, 3]).unwrap(), Shape::new([3, 2]).unwrap());
}
