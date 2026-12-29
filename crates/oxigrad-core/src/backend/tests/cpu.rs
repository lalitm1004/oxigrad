//! Tests for the [`CpuParallel`] reference backend.

use crate::{
    backend::{
        cpu::{CpuParallel, CpuSequential},
        traits::{
            Backend, CastOps, EqOps, FloatOps, FloatPredicateOps, IntegerOps, NumericOps, OrdOps,
            SelectOps, SignedOps,
        },
    },
    dtype::traits::Element,
    layout::{Layout, Shape},
};

/// Builds a contiguous `CpuParallel` buffer plus its layout from a slice.
fn from_slice<T: Element>(dims: &[usize], data: &[T]) -> (Vec<T>, Layout) {
    let shape = Shape::new(dims.to_vec()).unwrap();
    assert_eq!(shape.size(), data.len());
    (
        CpuParallel::from_slice(data, &()),
        Layout::contiguous(shape).unwrap(),
    )
}

// --- Backend base ---------------------------------------------------------

#[test]
fn from_slice_to_vec_roundtrip() {
    let (storage, _) = from_slice(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
    assert_eq!(CpuParallel::len(&storage), 4);
    assert_eq!(CpuParallel::to_vec(&storage), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn full() {
    let storage = CpuParallel::full(7i32, 3, &());
    assert_eq!(CpuParallel::to_vec(&storage), vec![7, 7, 7]);
}

#[test]
fn compact_transposed() {
    let storage = CpuParallel::from_slice(&[1, 2, 3, 4, 5, 6], &());
    let layout = Layout::contiguous(Shape::new([2, 3]).unwrap())
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert_eq!(
        CpuParallel::compact(&storage, &layout),
        vec![1, 4, 2, 5, 3, 6]
    );
}

// --- NumericOps binary ----------------------------------------------------

#[test]
fn add_sub_mul_div_rem_i32() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let (b, bl) = from_slice(&[2, 3], &[6, 5, 4, 3, 2, 1]);

    assert_eq!(CpuParallel::add(&a, &al, &b, &bl), vec![7, 7, 7, 7, 7, 7]);
    assert_eq!(
        CpuParallel::sub(&a, &al, &b, &bl),
        vec![-5, -3, -1, 1, 3, 5]
    );
    assert_eq!(
        CpuParallel::mul(&a, &al, &b, &bl),
        vec![6, 10, 12, 12, 10, 6]
    );
    assert_eq!(CpuParallel::div(&a, &al, &b, &bl), vec![0, 0, 0, 1, 2, 6]);
    assert_eq!(CpuParallel::rem(&a, &al, &b, &bl), vec![1, 2, 3, 1, 1, 0]);
}

#[test]
fn add_broadcast() {
    let a = CpuParallel::from_slice(&[1.0f32, 2.0, 3.0], &());
    let al = Layout::contiguous(Shape::new([3]).unwrap())
        .unwrap()
        .broadcast_to(&[2, 3])
        .unwrap();
    let (b, bl) = from_slice(&[2, 3], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

    assert_eq!(
        CpuParallel::add(&a, &al, &b, &bl),
        vec![11.0, 22.0, 33.0, 41.0, 52.0, 63.0]
    );
}

#[test]
fn add_transposed_input() {
    let a = CpuParallel::from_slice(&[1, 2, 3, 4, 5, 6], &());
    let al = Layout::contiguous(Shape::new([2, 3]).unwrap())
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let (b, bl) = from_slice(&[3, 2], &[10, 20, 30, 40, 50, 60]);

    assert_eq!(
        CpuParallel::add(&a, &al, &b, &bl),
        vec![11, 24, 32, 45, 53, 66]
    );
}

// --- NumericOps sum -------------------------------------------------------

#[test]
fn sum_all_axes_is_scalar() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(CpuParallel::sum(&a, &al, &[0, 1]), vec![21]);
}

#[test]
fn sum_one_axis() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(CpuParallel::sum(&a, &al, &[1]), vec![6, 15]);
    assert_eq!(CpuParallel::sum(&a, &al, &[0]), vec![5, 7, 9]);
}

#[test]
fn sum_subset_axes_3d() {
    let (a, al) = from_slice(&[2, 2, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(CpuParallel::sum(&a, &al, &[1]), vec![5, 7, 9, 17, 19, 21]);
}

#[test]
fn sum_empty_axes_is_copy() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(CpuParallel::sum(&a, &al, &[]), vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn sum_zero_size_output() {
    let (a, al) = from_slice::<f32>(&[0, 3], &[]);
    assert_eq!(CpuParallel::sum(&a, &al, &[1]), Vec::<f32>::new());
}

#[test]
fn sum_zero_size_reduced_axis() {
    let (a, al) = from_slice::<f32>(&[0, 3], &[]);
    assert_eq!(CpuParallel::sum(&a, &al, &[0]), vec![0.0, 0.0, 0.0]);
}

#[test]
fn sum_transposed() {
    let a = CpuParallel::from_slice(&[1, 2, 3, 4, 5, 6], &());
    let al = Layout::contiguous(Shape::new([2, 3]).unwrap())
        .unwrap()
        .transpose(0, 1)
        .unwrap(); // shape [3, 2], strides [1, 3]
    // Sum over axis 0 of the transposed layout = column sums of the original.
    assert_eq!(CpuParallel::sum(&a, &al, &[0]), vec![6, 15]);
}

// --- NumericOps matmul ----------------------------------------------------

#[test]
fn matmul_2d() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let (b, bl) = from_slice(&[3, 2], &[7, 8, 9, 10, 11, 12]);
    assert_eq!(
        CpuParallel::matmul(&a, &al, &b, &bl),
        vec![58, 64, 139, 154]
    );
}

#[test]
fn matmul_batched() {
    let (a, al) = from_slice(&[2, 2, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let (b, bl) = from_slice(&[2, 3, 2], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(
        CpuParallel::matmul(&a, &al, &b, &bl),
        vec![22, 28, 49, 64, 220, 244, 301, 334]
    );
}

#[test]
fn matmul_zero_batch() {
    let (a, al) = from_slice::<f32>(&[0, 2, 3], &[]);
    let (b, bl) = from_slice::<f32>(&[0, 3, 2], &[]);
    assert_eq!(CpuParallel::matmul(&a, &al, &b, &bl), Vec::<f32>::new());
}

// --- SignedOps ------------------------------------------------------------

#[test]
fn neg_abs_signum_i32() {
    let (a, al) = from_slice(&[3], &[-3, 0, 3]);
    assert_eq!(CpuParallel::neg(&a, &al), vec![3, 0, -3]);
    assert_eq!(CpuParallel::abs(&a, &al), vec![3, 0, 3]);
    assert_eq!(CpuParallel::signum(&a, &al), vec![-1, 0, 1]);
}

// --- IntegerOps -----------------------------------------------------------

#[test]
fn bitwise() {
    let (a, al) = from_slice(&[2], &[0b1100u8, 0b1010]);
    let (b, bl) = from_slice(&[2], &[0b1010u8, 0b1100]);
    assert_eq!(CpuParallel::bitand(&a, &al, &b, &bl), vec![0b1000, 0b1000]);
    assert_eq!(CpuParallel::bitor(&a, &al, &b, &bl), vec![0b1110, 0b1110]);
    assert_eq!(CpuParallel::bitxor(&a, &al, &b, &bl), vec![0b0110, 0b0110]);
}

#[test]
fn shifts() {
    let (a, al) = from_slice(&[2], &[1i32, 4]);
    assert_eq!(CpuParallel::shl(&a, &al, 2), vec![4, 16]);
    assert_eq!(CpuParallel::shr(&a, &al, 1), vec![0, 2]);
}

#[test]
fn integer_min_max_clamp() {
    let (a, al) = from_slice(&[3], &[1i32, 5, 10]);
    let (b, bl) = from_slice(&[3], &[3i32, 3, 3]);
    assert_eq!(CpuParallel::min(&a, &al, &b, &bl), vec![1, 3, 3]);
    assert_eq!(CpuParallel::max(&a, &al, &b, &bl), vec![3, 5, 10]);
    assert_eq!(CpuParallel::clamp(&a, &al, 2, 7), vec![2, 5, 7]);
}

// --- FloatOps -------------------------------------------------------------

#[test]
fn float_math() {
    let (a, al) = from_slice(&[2], &[4.0f64, 9.0]);
    assert_eq!(CpuParallel::sqrt(&a, &al), vec![2.0, 3.0]);
    assert_eq!(CpuParallel::powi(&a, &al, 2), vec![16.0, 81.0]);
    // `powf` with a fractional exponent is not exact; compare against `std`.
    let powf_expected: Vec<f64> = [4.0f64, 9.0].iter().map(|x| x.powf(0.5)).collect();
    assert_eq!(CpuParallel::powf(&a, &al, 0.5), powf_expected);

    let (zero, zl) = from_slice(&[1], &[0.0f64]);
    assert_eq!(CpuParallel::exp(&zero, &zl), vec![1.0]);

    let (one, ol) = from_slice(&[1], &[1.0f64]);
    assert_eq!(CpuParallel::ln(&one, &ol), vec![0.0]);
}

#[test]
fn float_rounding() {
    let (a, al) = from_slice(&[3], &[1.7f64, 1.2, 2.5]);
    assert_eq!(CpuParallel::floor(&a, &al), vec![1.0, 1.0, 2.0]);
    assert_eq!(CpuParallel::ceil(&a, &al), vec![2.0, 2.0, 3.0]);
    assert_eq!(CpuParallel::round(&a, &al), vec![2.0, 1.0, 3.0]);
}

#[test]
fn float_min_max_clamp() {
    let (a, al) = from_slice(&[2], &[1.0f64, 5.0]);
    let (b, bl) = from_slice(&[2], &[2.0f64, 1.0]);
    assert_eq!(CpuParallel::min(&a, &al, &b, &bl), vec![1.0, 1.0]);
    assert_eq!(CpuParallel::max(&a, &al, &b, &bl), vec![2.0, 5.0]);
    assert_eq!(CpuParallel::clamp(&a, &al, 2.0, 4.0), vec![2.0, 4.0]);
}

#[test]
fn float_min_ignores_nan() {
    let (a, al) = from_slice(&[2], &[f64::NAN, 1.0]);
    let (b, bl) = from_slice(&[2], &[1.0f64, f64::NAN]);
    // `min(NaN, 1.0) == 1.0` and `min(1.0, NaN) == 1.0` (IEEE minNum).
    assert_eq!(CpuParallel::min(&a, &al, &b, &bl), vec![1.0, 1.0]);
}

// --- CastOps --------------------------------------------------------------

#[test]
fn cast_i32_to_f32() {
    let (a, al) = from_slice(&[3], &[1i32, 2, 3]);
    assert_eq!(
        <CpuParallel as CastOps<i32, f32>>::cast(&a, &al),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn cast_f32_to_i32_truncates() {
    let (a, al) = from_slice(&[2], &[1.9f32, -2.7]);
    assert_eq!(
        <CpuParallel as CastOps<f32, i32>>::cast(&a, &al),
        vec![1, -2]
    );
}

#[test]
fn cast_i8_to_u8_wraps() {
    let (a, al) = from_slice(&[3], &[-1i8, 0, 1]);
    assert_eq!(
        <CpuParallel as CastOps<i8, u8>>::cast(&a, &al),
        vec![255, 0, 1]
    );
}

#[test]
fn prod() {
    let (a, al) = from_slice(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(CpuParallel::prod(&a, &al, &[1]), vec![6, 120]);
    assert_eq!(CpuParallel::prod(&a, &al, &[0, 1]), vec![720]);
}

#[test]
fn mean() {
    let (a, al) = from_slice(&[2, 3], &[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(CpuParallel::mean(&a, &al, &[1]), vec![2.0, 5.0]);
    assert_eq!(CpuParallel::mean(&a, &al, &[0, 1]), vec![3.5]);
}

#[test]
fn scalar_ops() {
    let (a, al) = from_slice(&[3], &[1, 2, 3]);
    assert_eq!(CpuParallel::add_scalar(&a, &al, 10), vec![11, 12, 13]);
    assert_eq!(CpuParallel::sub_scalar(&a, &al, 1), vec![0, 1, 2]);
    assert_eq!(CpuParallel::mul_scalar(&a, &al, 2), vec![2, 4, 6]);
    assert_eq!(CpuParallel::div_scalar(&a, &al, 2), vec![0, 1, 1]);
}

#[test]
fn float_math_extras() {
    let (a, al) = from_slice(&[2], &[0.0f64, 4.0]);
    assert_eq!(CpuParallel::tanh(&a, &al), vec![0.0, 4.0f64.tanh()]);
    assert_eq!(CpuParallel::sin(&a, &al), vec![0.0, 4.0f64.sin()]);
    assert_eq!(CpuParallel::cos(&a, &al), vec![1.0, 4.0f64.cos()]);
    assert_eq!(CpuParallel::log2(&a, &al), vec![f64::NEG_INFINITY, 2.0]);
    assert_eq!(
        CpuParallel::log10(&a, &al),
        vec![f64::NEG_INFINITY, 4.0f64.log10()]
    );
    assert_eq!(CpuParallel::exp2(&a, &al), vec![1.0, 16.0]);
    assert_eq!(CpuParallel::recip(&a, &al), vec![f64::INFINITY, 0.25]);
}

#[test]
fn float_rsqrt_sigmoid() {
    let (a, al) = from_slice(&[1], &[4.0f64]);
    assert_eq!(CpuParallel::rsqrt(&a, &al), vec![0.5]);

    let (z, zl) = from_slice(&[1], &[0.0f64]);
    assert_eq!(CpuParallel::sigmoid(&z, &zl), vec![0.5]);
}

#[test]
fn eq_ops() {
    let (a, al) = from_slice(&[3], &[1i32, 2, 3]);
    let (b, bl) = from_slice(&[3], &[1i32, 3, 2]);
    assert_eq!(
        <CpuParallel as EqOps<i32>>::eq(&a, &al, &b, &bl),
        vec![true, false, false]
    );
    assert_eq!(
        <CpuParallel as EqOps<i32>>::ne(&a, &al, &b, &bl),
        vec![false, true, true]
    );
}

#[test]
fn eq_ops_bool() {
    // EqOps works for bool, which is not Numeric and so has no ordering.
    let (a, al) = from_slice(&[2], &[true, false]);
    let (b, bl) = from_slice(&[2], &[true, true]);
    assert_eq!(
        <CpuParallel as EqOps<bool>>::eq(&a, &al, &b, &bl),
        vec![true, false]
    );
}

#[test]
fn ord_ops() {
    let (a, al) = from_slice(&[3], &[1i32, 2, 3]);
    let (b, bl) = from_slice(&[3], &[1i32, 3, 2]);
    assert_eq!(
        <CpuParallel as OrdOps<i32>>::lt(&a, &al, &b, &bl),
        vec![false, true, false]
    );
    assert_eq!(
        <CpuParallel as OrdOps<i32>>::le(&a, &al, &b, &bl),
        vec![true, true, false]
    );
    assert_eq!(
        <CpuParallel as OrdOps<i32>>::gt(&a, &al, &b, &bl),
        vec![false, false, true]
    );
    assert_eq!(
        <CpuParallel as OrdOps<i32>>::ge(&a, &al, &b, &bl),
        vec![true, false, true]
    );
}

#[test]
fn float_predicates() {
    let (a, al) = from_slice(&[3], &[f64::NAN, f64::INFINITY, 1.0]);
    assert_eq!(
        <CpuParallel as FloatPredicateOps<f64>>::is_nan(&a, &al),
        vec![true, false, false]
    );
    assert_eq!(
        <CpuParallel as FloatPredicateOps<f64>>::is_finite(&a, &al),
        vec![false, false, true]
    );
}

#[test]
fn select() {
    let cond = CpuParallel::from_slice(&[true, false, true], &());
    let cond_l = Layout::contiguous(Shape::new([3]).unwrap()).unwrap();
    let (a, al) = from_slice(&[3], &[1i32, 2, 3]);
    let (b, bl) = from_slice(&[3], &[10i32, 20, 30]);
    assert_eq!(
        <CpuParallel as SelectOps<i32>>::select(&cond, &cond_l, &a, &al, &b, &bl),
        vec![1, 20, 3]
    );
}

// --- Sequential vs parallel backend --------------------------------------

#[test]
fn sequential_matches_parallel() {
    let (a, al) = from_slice(&[2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (b, bl) = from_slice(&[2, 3], &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    let (t, tl) = from_slice(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let cl = Layout::contiguous(Shape::new([2, 3]).unwrap()).unwrap();

    assert_eq!(
        <CpuSequential as NumericOps<f32>>::add(&a, &al, &b, &bl),
        CpuParallel::add(&a, &al, &b, &bl)
    );
    assert_eq!(
        <CpuSequential as NumericOps<f32>>::sum(&a, &al, &[1]),
        CpuParallel::sum(&a, &al, &[1])
    );
    assert_eq!(
        <CpuSequential as NumericOps<f32>>::matmul(&a, &al, &t, &tl),
        CpuParallel::matmul(&a, &al, &t, &tl)
    );
    assert_eq!(
        <CpuSequential as FloatOps<f32>>::mean(&a, &al, &[0, 1]),
        CpuParallel::mean(&a, &al, &[0, 1])
    );
    assert_eq!(
        <CpuSequential as FloatOps<f32>>::tanh(&a, &al),
        CpuParallel::tanh(&a, &al)
    );
    assert_eq!(
        <CpuSequential as SignedOps<f32>>::abs(&a, &al),
        CpuParallel::abs(&a, &al)
    );
    assert_eq!(
        <CpuSequential as SelectOps<f32>>::select(
            &CpuParallel::from_slice(&[true, false, true, false, true, false], &()),
            &cl,
            &a,
            &al,
            &b,
            &bl
        ),
        CpuParallel::select(
            &CpuParallel::from_slice(&[true, false, true, false, true, false], &()),
            &cl,
            &a,
            &al,
            &b,
            &bl
        )
    );
}

mod prop {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;

    /// Finite `f32` values (avoiding `NaN`/infinity, which break `assert_eq!`).
    fn small_f32() -> impl Strategy<Value = f32> {
        any::<i32>().prop_map(|x| (x % 100) as f32)
    }

    proptest! {
        #[test]
        fn add_matches_naive(a in vec(small_f32(), 6), b in vec(small_f32(), 6)) {
            let (a_s, al) = from_slice(&[2, 3], &a);
            let (b_s, bl) = from_slice(&[2, 3], &b);
            let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            prop_assert_eq!(CpuParallel::add(&a_s, &al, &b_s, &bl), expected);
        }

        #[test]
        fn sum_matches_naive(a in vec(small_f32(), 24)) {
            let (a_s, al) = from_slice(&[2, 3, 4], &a);
            let mut expected = vec![0.0f32; 8];
            for i in 0..2 {
                for j in 0..3 {
                    for k in 0..4 {
                        expected[i * 4 + k] += a[(i * 3 + j) * 4 + k];
                    }
                }
            }
            prop_assert_eq!(CpuParallel::sum(&a_s, &al, &[1]), expected);
        }

        #[test]
        fn cast_matches_as(v in any::<f32>()) {
            let (a, al) = from_slice(&[1], &[v]);
            prop_assert_eq!(<CpuParallel as CastOps<f32, i32>>::cast(&a, &al), vec![v as i32]);
        }

        #[test]
        fn matmul_matches_naive(a in vec(small_f32(), 6), b in vec(small_f32(), 6)) {
            let (a_s, al) = from_slice(&[2, 3], &a);
            let (b_s, bl) = from_slice(&[3, 2], &b);
            let mut expected = vec![0.0f32; 4];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..3 {
                        expected[i * 2 + j] += a[i * 3 + k] * b[k * 2 + j];
                    }
                }
            }
            prop_assert_eq!(CpuParallel::matmul(&a_s, &al, &b_s, &bl), expected);
        }
    }
}
