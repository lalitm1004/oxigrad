//! Tests for the [`Integer`] trait and its signed/unsigned marker split.

use crate::dtype::traits::{Integer, Numeric, Signed, SignedInteger, UnsignedInteger};

#[test]
fn bounds_and_bits() {
    assert_eq!(<i8 as Integer>::MIN, i8::MIN);
    assert_eq!(<i8 as Integer>::MAX, i8::MAX);
    assert_eq!(<i8 as Integer>::BITS, 8);
    assert_eq!(<u16 as Integer>::BITS, 16);
    assert_eq!(<u64 as Integer>::BITS, 64);
}

#[test]
fn bit_ops() {
    assert_eq!(<u8 as Integer>::leading_zeros(0b0000_0001), 7);
    assert_eq!(<u8 as Integer>::trailing_zeros(0b0001_0000), 4);
    assert_eq!(<u8 as Integer>::count_ones(0b1011_0000), 3);
}

#[test]
fn pow() {
    assert_eq!(<i32 as Integer>::pow(2, 10), 1024);
    assert_eq!(<u32 as Integer>::pow(3, 3), 27);
    assert_eq!(<u64 as Integer>::pow(10, 0), 1);
}

#[test]
fn pow_edge_cases() {
    assert_eq!(<u32 as Integer>::pow(0, 0), 1);
    assert_eq!(<u32 as Integer>::pow(0, 5), 0);
    assert_eq!(<u64 as Integer>::pow(1, u32::MAX), 1);
}

#[test]
fn checked_arithmetic() {
    assert_eq!(<i32 as Integer>::checked_add(i32::MAX, 1), None);
    assert_eq!(<i32 as Integer>::checked_add(1, 2), Some(3));

    assert_eq!(<i32 as Integer>::checked_sub(i32::MIN, 1), None);
    assert_eq!(<i32 as Integer>::checked_sub(5, 3), Some(2));

    assert_eq!(<i32 as Integer>::checked_mul(1_000_000, 1_000_000), None);
    assert_eq!(<u32 as Integer>::checked_mul(2, 3), Some(6));

    assert_eq!(<i32 as Integer>::checked_div(i32::MIN, -1), None);
    assert_eq!(<i32 as Integer>::checked_div(6, 3), Some(2));

    assert_eq!(<i32 as Integer>::checked_rem(1, 0), None);
    assert_eq!(<i32 as Integer>::checked_rem(7, 3), Some(1));
}

#[test]
fn signed_unsigned_split() {
    fn assert_signed_integer<T: SignedInteger>() {}
    fn assert_unsigned_integer<T: UnsignedInteger>() {}
    fn assert_signed<T: Signed>() {}

    // The signed half implements SignedInteger (and therefore Signed).
    assert_signed_integer::<i8>();
    assert_signed_integer::<i16>();
    assert_signed_integer::<i32>();
    assert_signed_integer::<i64>();

    // The unsigned half implements UnsignedInteger only.
    assert_unsigned_integer::<u8>();
    assert_unsigned_integer::<u16>();
    assert_unsigned_integer::<u32>();
    assert_unsigned_integer::<u64>();

    // Floats are Signed but not Integer.
    assert_signed::<f32>();
    assert_signed::<f64>();
}

#[test]
fn numeric_min_max_clamp() {
    assert_eq!(<i32 as Numeric>::min(1, 3), 1);
    assert_eq!(<i32 as Numeric>::max(1, 3), 3);
    assert_eq!(<i32 as Numeric>::clamp(10, 0, 7), 7);
    assert_eq!(<i32 as Numeric>::clamp(-1, 0, 7), 0);
    assert_eq!(<u8 as Numeric>::max(200, 255), 255);
}

mod prop {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn checked_ops_match_std(a in any::<i32>(), b in any::<i32>()) {
            assert_eq!(<i32 as Integer>::checked_add(a, b), a.checked_add(b));
            assert_eq!(<i32 as Integer>::checked_sub(a, b), a.checked_sub(b));
            assert_eq!(<i32 as Integer>::checked_mul(a, b), a.checked_mul(b));
            assert_eq!(<i32 as Integer>::checked_div(a, b), a.checked_div(b));
            assert_eq!(<i32 as Integer>::checked_rem(a, b), a.checked_rem(b));
        }
    }
}
