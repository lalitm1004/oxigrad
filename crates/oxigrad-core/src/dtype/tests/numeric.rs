//! Tests for the [`Numeric`] trait.

use crate::dtype::traits::Numeric;

#[test]
fn identities() {
    assert_eq!(<i32 as Numeric>::ZERO, 0);
    assert_eq!(<i32 as Numeric>::ONE, 1);
    assert_eq!(<u64 as Numeric>::ZERO, 0);
    assert_eq!(<f64 as Numeric>::ZERO, 0.0);
    assert_eq!(<f64 as Numeric>::ONE, 1.0);
}

#[test]
fn is_zero() {
    assert!(<i32 as Numeric>::is_zero(0));
    assert!(!<i32 as Numeric>::is_zero(1));
    assert!(<f32 as Numeric>::is_zero(0.0));
    assert!(!<f32 as Numeric>::is_zero(1.0));
}
