//! Tests for the [`Cast`]/[`FromCast`] matrix.

use crate::dtype::traits::{Cast, Numeric};

#[test]
fn identity() {
    assert_eq!(42i32.cast::<i32>(), 42);
    assert_eq!(1.5f64.cast::<f64>(), 1.5);
    assert!(true.cast::<bool>());
}

#[test]
fn between_numerics() {
    assert_eq!(3i32.cast::<f64>(), 3.0);
    assert_eq!(3.99f64.cast::<i32>(), 3); // `as` truncates toward zero
    assert_eq!(255u8.cast::<u16>(), 255);
    assert_eq!((-1i8).cast::<u8>(), 255); // two's-complement wrap
    assert_eq!(1_000u16.cast::<u8>(), 232); // truncation mod 256
}

#[test]
fn from_bool() {
    assert_eq!(true.cast::<i32>(), 1);
    assert_eq!(false.cast::<i32>(), 0);
    assert_eq!(true.cast::<f32>(), 1.0);
    assert_eq!(false.cast::<f64>(), 0.0);
}

#[test]
fn float_to_int_saturates() {
    // Rust `as` casts saturate out-of-range floats and turn NaN into 0.
    assert_eq!(f64::INFINITY.cast::<i64>(), i64::MAX);
    assert_eq!(f64::NEG_INFINITY.cast::<i64>(), i64::MIN);
    assert_eq!(f64::NAN.cast::<i32>(), 0);
    assert_eq!(f64::INFINITY.cast::<u8>(), u8::MAX);
    assert_eq!((-1.0f64).cast::<u32>(), 0); // negatives clamp to zero
}

#[test]
fn matrix_is_complete() {
    // Exercises every ordered pair of the cast matrix. A missing `FromCast`
    // impl anywhere below fails to compile, pinning the matrix complete.
    macro_rules! cast_into {
        ($v:expr, [$($dst:ty),* $(,)?]) => {
            $(
                let _ = ($v).cast::<$dst>();
            )*
        };
    }

    macro_rules! numeric_sources {
        ([$($src:ty),* $(,)?] => $dsts:tt) => {
            $(
                cast_into!(<$src as Numeric>::ZERO, $dsts);
            )*
        };
    }

    // Every numeric source to every numeric target (identity included).
    numeric_sources! {
        [i8, i16, i32, i64, u8, u16, u32, u64, f32, f64] =>
        [i8, i16, i32, i64, u8, u16, u32, u64, f32, f64]
    }

    // `bool` to every numeric target, plus the identity case.
    cast_into!(
        false,
        [i8, i16, i32, i64, u8, u16, u32, u64, f32, f64, bool]
    );
}

#[test]
fn integer_roundtrip_is_identity() {
    // Widening then narrowing back must reproduce the original exactly.
    for v in i8::MIN..=i8::MAX {
        assert_eq!(v.cast::<i16>().cast::<i8>(), v);
    }
    for v in u8::MIN..=u8::MAX {
        assert_eq!(v.cast::<u16>().cast::<u8>(), v);
    }
}

mod prop {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn integer_casts_match_as(v in any::<i32>()) {
            assert_eq!(v.cast::<i8>(), v as i8);
            assert_eq!(v.cast::<i16>(), v as i16);
            assert_eq!(v.cast::<i64>(), v as i64);
            assert_eq!(v.cast::<u8>(), v as u8);
            assert_eq!(v.cast::<u16>(), v as u16);
            assert_eq!(v.cast::<u32>(), v as u32);
            assert_eq!(v.cast::<u64>(), v as u64);
            assert_eq!(v.cast::<f32>(), v as f32);
            assert_eq!(v.cast::<f64>(), v as f64);
        }

        #[test]
        fn float_to_int_casts_match_as(v in any::<f64>()) {
            assert_eq!(v.cast::<i8>(), v as i8);
            assert_eq!(v.cast::<i32>(), v as i32);
            assert_eq!(v.cast::<i64>(), v as i64);
            assert_eq!(v.cast::<u8>(), v as u8);
            assert_eq!(v.cast::<u64>(), v as u64);
        }

        #[test]
        fn float_to_float_cast_matches_as(v in any::<f64>()) {
            let got: f32 = v.cast();
            if v.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got, v as f32);
            }
        }
    }
}
