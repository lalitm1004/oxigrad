//! Tests for the [`Signed`] trait.

use crate::dtype::traits::Signed;

#[test]
fn integer_ops() {
    assert_eq!(<i32 as Signed>::abs(-5), 5);
    assert_eq!(<i32 as Signed>::abs(5), 5);

    assert_eq!(<i32 as Signed>::signum(-5), -1);
    assert_eq!(<i32 as Signed>::signum(0), 0);
    assert_eq!(<i32 as Signed>::signum(5), 1);

    assert!(<i32 as Signed>::is_positive(5));
    assert!(!<i32 as Signed>::is_positive(-5));
    assert!(!<i32 as Signed>::is_positive(0));

    assert!(<i32 as Signed>::is_negative(-5));
    assert!(!<i32 as Signed>::is_negative(5));
    assert!(!<i32 as Signed>::is_negative(0));
}

#[test]
fn float_nan_and_negative_zero() {
    // NaN must report neither positive nor negative.
    assert!(!<f32 as Signed>::is_positive(f32::NAN));
    assert!(!<f32 as Signed>::is_negative(f32::NAN));

    // -0.0 is neither strictly positive nor strictly negative.
    assert!(!<f32 as Signed>::is_positive(-0.0));
    assert!(!<f32 as Signed>::is_negative(-0.0));

    assert!(<f32 as Signed>::is_positive(0.5));
    assert!(<f32 as Signed>::is_negative(-0.5));
}
