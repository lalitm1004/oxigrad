//! Tests for the [`Float`] trait.

use crate::dtype::traits::{Float, Numeric, Signed};

#[test]
fn constants() {
    assert_eq!(<f32 as Float>::EPSILON, f32::EPSILON);
    assert_eq!(<f64 as Float>::MIN, f64::MIN);
    assert_eq!(<f64 as Float>::MAX, f64::MAX);

    assert!(!Float::is_finite(<f64 as Float>::INFINITY));
    assert!(Float::is_nan(<f64 as Float>::NAN));
}

#[test]
fn math() {
    assert_eq!(<f64 as Float>::sqrt(4.0), 2.0);
    assert_eq!(<f64 as Float>::exp(0.0), 1.0);
    assert_eq!(<f64 as Float>::ln(1.0), 0.0);
    assert_eq!(<f64 as Float>::powi(2.0, 10), 1024.0);
    assert_eq!(<f64 as Float>::powf(2.0, 3.0), 8.0);
    assert_eq!(<f64 as Float>::floor(1.7), 1.0);
    assert_eq!(<f64 as Float>::ceil(1.2), 2.0);
    assert_eq!(<f64 as Float>::round(2.5), 3.0);
}

#[test]
fn special_value_math() {
    assert!(Float::is_nan(<f64 as Float>::sqrt(-1.0)));
    assert_eq!(<f64 as Float>::ln(0.0), f64::NEG_INFINITY);
    assert_eq!(<f64 as Float>::exp(f64::NEG_INFINITY), 0.0);
    assert_eq!(<f64 as Float>::exp(f64::INFINITY), f64::INFINITY);
}

#[test]
fn exp_approximates_e() {
    let e = <f64 as Float>::exp(1.0);
    assert!((e - std::f64::consts::E).abs() < 1e-15, "{e} != E");
}

#[test]
fn min_max_clamp() {
    assert_eq!(<f64 as Numeric>::min(1.0, 2.0), 1.0);
    assert_eq!(<f64 as Numeric>::max(1.0, 2.0), 2.0);

    assert_eq!(<f64 as Numeric>::clamp(5.0, 0.0, 1.0), 1.0);
    assert_eq!(<f64 as Numeric>::clamp(0.5, 0.0, 1.0), 0.5);
    assert_eq!(<f64 as Numeric>::clamp(-1.0, 0.0, 1.0), 0.0);
}

#[test]
fn min_max_ignore_nan() {
    let nan = f64::NAN;
    assert_eq!(<f64 as Numeric>::min(nan, 1.0), 1.0);
    assert_eq!(<f64 as Numeric>::max(nan, 1.0), 1.0);
    // Only when both operands are NaN does NaN come back out.
    assert!(Float::is_nan(<f64 as Numeric>::min(nan, nan)));
}

#[test]
fn clamp_nan_semantics() {
    // A NaN value passes through unchanged.
    assert!(Float::is_nan(<f64 as Numeric>::clamp(f64::NAN, 0.0, 1.0)));
}

#[test]
#[should_panic]
fn clamp_panics_on_nan_bound() {
    let _ = <f64 as Numeric>::clamp(0.5, f64::NAN, 1.0);
}

#[test]
fn finite_and_nan() {
    assert!(Float::is_finite(<f64 as Numeric>::ZERO));
    assert!(!Float::is_finite(<f64 as Float>::INFINITY));
    assert!(!Float::is_finite(<f64 as Float>::NAN));

    assert!(Float::is_nan(<f64 as Float>::NAN));
    assert!(!Float::is_nan(<f64 as Numeric>::ONE));
}

#[test]
fn math_extras() {
    assert_eq!(<f64 as Float>::tanh(0.0), 0.0);
    assert_eq!(<f64 as Float>::sinh(0.0), 0.0);
    assert_eq!(<f64 as Float>::cosh(0.0), 1.0);
    assert_eq!(<f64 as Float>::sin(0.0), 0.0);
    assert_eq!(<f64 as Float>::cos(0.0), 1.0);
    assert_eq!(<f64 as Float>::tan(0.0), 0.0);
    assert_eq!(<f64 as Float>::log2(8.0), 3.0);
    assert_eq!(<f64 as Float>::log10(1000.0), 3.0);
    assert_eq!(<f64 as Float>::exp2(3.0), 8.0);
    assert_eq!(<f64 as Float>::recip(4.0), 0.25);
    assert_eq!(<f64 as Float>::ln_1p(0.0), 0.0);
    assert_eq!(<f64 as Float>::exp_m1(0.0), 0.0);
}

#[test]
fn rsqrt_sigmoid() {
    assert_eq!(<f64 as Float>::rsqrt(4.0), 0.5);
    assert_eq!(<f64 as Float>::sigmoid(0.0), 0.5);
    assert_eq!(<f64 as Float>::sigmoid(f64::NEG_INFINITY), 0.0);
    assert_eq!(<f64 as Float>::sigmoid(f64::INFINITY), 1.0);
}

mod prop {
    use super::*;
    use proptest::prelude::*;

    fn assert_float_eq(a: f64, b: f64) {
        if a.is_nan() {
            assert!(b.is_nan());
        } else {
            assert_eq!(a, b);
        }
    }

    proptest! {
        #[test]
        fn ops_match_std(a in any::<f64>(), b in any::<f64>()) {
            assert_float_eq(<f64 as Numeric>::min(a, b), a.min(b));
            assert_float_eq(<f64 as Numeric>::max(a, b), a.max(b));
            assert_float_eq(<f64 as Signed>::abs(a), a.abs());
            assert_float_eq(<f64 as Float>::floor(a), a.floor());
            assert_float_eq(<f64 as Float>::ceil(a), a.ceil());
            assert_float_eq(<f64 as Float>::round(a), a.round());

            assert_eq!(<f64 as Float>::is_finite(a), a.is_finite());
            assert_eq!(<f64 as Float>::is_nan(a), a.is_nan());
        }

        #[test]
        fn math_matches_std(a in any::<f64>(), b in any::<f64>(), n in any::<i32>()) {
            assert_float_eq(<f64 as Float>::sqrt(a), a.sqrt());
            assert_float_eq(<f64 as Float>::exp(a), a.exp());
            assert_float_eq(<f64 as Float>::ln(a), a.ln());
            assert_float_eq(<f64 as Float>::powi(a, n), a.powi(n));
            assert_float_eq(<f64 as Float>::powf(a, b), a.powf(b));
        }
    }
}
