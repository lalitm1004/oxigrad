//! Tests for the [`Tensor`] type.

use crate::{
    backend::cpu::CpuParallel,
    dtype::traits::Element,
    tensor::{Tensor, TensorError},
};

/// Builds a CPU tensor from a slice and shape.
fn t<T: Element>(dims: &[usize], data: &[T]) -> Tensor<T, CpuParallel> {
    Tensor::new(data, dims, ()).unwrap()
}

fn assert_data<T: Element>(tensor: &Tensor<T, CpuParallel>, expected: &[T]) {
    assert_eq!(tensor.to_vec().as_slice(), expected);
}

#[test]
fn new_and_accessors() {
    let x = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(x.shape().dims(), &[2, 3]);
    assert_eq!(x.rank(), 2);
    assert_eq!(x.size(), 6);
    assert_data(&x, &[1, 2, 3, 4, 5, 6]);
}

#[test]
fn new_data_size_mismatch() {
    let err = Tensor::<i32, CpuParallel>::new(&[1, 2, 3], &[2, 2], ()).unwrap_err();
    assert!(matches!(
        err,
        TensorError::DataSizeMismatch {
            expected: 4,
            actual: 3
        }
    ));
}

#[test]
fn display_and_debug_format() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(
        format!("{}", a),
        "Tensor([[1, 2, 3], [4, 5, 6]], dtype=i32)"
    );
    assert_eq!(
        format!("{:?}", a),
        "Tensor([[1, 2, 3], [4, 5, 6]], dtype=i32)"
    );

    let f = t(&[2], &[1.0f32, 2.5]);
    assert_eq!(format!("{}", f), "Tensor([1.0, 2.5], dtype=f32)");

    let s = t(&[], &[42i32]);
    assert_eq!(format!("{}", s), "Tensor(42, dtype=i32)");

    let b = t(&[3], &[true, false, true]);
    assert_eq!(format!("{}", b), "Tensor([true, false, true], dtype=bool)");
}

#[test]
fn full_and_item() {
    let x = Tensor::<i32, CpuParallel>::full(7, &[2, 2], ()).unwrap();
    assert_data(&x, &[7, 7, 7, 7]);

    let s = t(&[], &[42i32]);
    assert_eq!(s.item().unwrap(), 42);
}

#[test]
fn transpose_narrow_squeeze_unsqueeze() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let tr = a.transpose(0, 1).unwrap();
    assert_eq!(tr.shape().dims(), &[3, 2]);
    assert_data(&tr, &[1, 4, 2, 5, 3, 6]);

    let n = t(&[5], &[1, 2, 3, 4, 5]).narrow(0, 1, 3).unwrap();
    assert_data(&n, &[2, 3, 4]);

    let sq = t(&[1, 3, 1], &[1, 2, 3]).squeeze().unwrap();
    assert_eq!(sq.shape().dims(), &[3]);
    assert_eq!(sq.unsqueeze(0).unwrap().shape().dims(), &[1, 3]);
}

#[test]
fn reshape() {
    let a = t(&[6], &[1, 2, 3, 4, 5, 6]);
    let r = a.reshape(&[2, 3]).unwrap();
    assert_eq!(r.shape().dims(), &[2, 3]);
    assert_data(&r, &[1, 2, 3, 4, 5, 6]);
}

#[test]
fn add_broadcast() {
    let a = t(&[3], &[1, 2, 3]);
    let b = t(&[2, 3], &[10, 20, 30, 40, 50, 60]);
    let c = a.add(&b).unwrap();
    assert_data(&c, &[11, 22, 33, 41, 52, 63]);
}

#[test]
fn binary_operators() {
    let a = t(&[3], &[10, 20, 30]);
    let b = t(&[3], &[1, 2, 3]);
    assert_data(&(&a + &b), &[11, 22, 33]);
    assert_data(&(&a - &b), &[9, 18, 27]);
    assert_data(&(&a * &b), &[10, 40, 90]);
    assert_data(&(&a / &b), &[10, 10, 10]);
    assert_data(&(&a % &b), &[0, 0, 0]);
}

#[test]
fn scalar_operators() {
    let a = t(&[3], &[1, 2, 3]);
    assert_data(&(&a + 10), &[11, 12, 13]);
    assert_data(&(&a * 2), &[2, 4, 6]);
    assert_data(&(&a - 1), &[0, 1, 2]);
}

#[test]
fn neg_abs_signum() {
    let a = t(&[3], &[-3, 0, 3]);
    assert_data(&a.neg().unwrap(), &[3, 0, -3]);
    assert_data(&(-&a), &[3, 0, -3]);
    assert_data(&a.abs().unwrap(), &[3, 0, 3]);
    assert_data(&a.signum().unwrap(), &[-1, 0, 1]);
}

#[test]
fn min_max_clamp() {
    let a = t(&[3], &[1, 5, 10]);
    let b = t(&[3], &[3, 3, 3]);
    assert_data(&a.min(&b).unwrap(), &[1, 3, 3]);
    assert_data(&a.max(&b).unwrap(), &[3, 5, 10]);
    assert_data(&a.clamp(2, 7).unwrap(), &[2, 5, 7]);
}

#[test]
fn sum_prod() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert_data(&a.sum(&[1]).unwrap(), &[6, 15]);
    assert_data(&a.sum(&[0, 1]).unwrap(), &[21]);
    assert_data(&a.prod(&[1]).unwrap(), &[6, 120]);
}

#[test]
fn mean() {
    let a = t(&[2, 3], &[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_data(&a.mean(&[1]).unwrap(), &[2.0, 5.0]);
    assert_data(&a.mean(&[0, 1]).unwrap(), &[3.5]);
}

#[test]
fn sum_bad_axis() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    assert!(matches!(
        a.sum(&[5]).unwrap_err(),
        TensorError::BadAxis { axis: 5, rank: 2 }
    ));
}

#[test]
fn matmul_2d() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let b = t(&[3, 2], &[7, 8, 9, 10, 11, 12]);
    assert_data(&a.matmul(&b).unwrap(), &[58, 64, 139, 154]);
}

#[test]
fn matmul_batched() {
    let a = t(&[2, 2, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let b = t(&[2, 3, 2], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_data(
        &a.matmul(&b).unwrap(),
        &[22, 28, 49, 64, 220, 244, 301, 334],
    );
}

#[test]
fn matmul_rank_error() {
    let a = t(&[3], &[1, 2, 3]);
    let b = t(&[3], &[1, 2, 3]);
    assert!(matches!(
        a.matmul(&b).unwrap_err(),
        TensorError::MatmulRank { a: 1, b: 1 }
    ));
}

#[test]
fn matmul_inner_error() {
    let a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let b = t(&[4, 2], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(matches!(
        a.matmul(&b).unwrap_err(),
        TensorError::MatmulInner { a: 3, b: 4 }
    ));
}

#[test]
fn float_math() {
    let a = t(&[2], &[4.0f64, 9.0]);
    assert_data(&a.sqrt().unwrap(), &[2.0, 3.0]);
    assert_data(&a.recip().unwrap(), &[0.25, 1.0 / 9.0]);
    assert_data(&a.rsqrt().unwrap(), &[0.5, 1.0 / 3.0]);

    let z = t(&[1], &[0.0f64]);
    assert_data(&z.exp().unwrap(), &[1.0]);
    assert_data(&z.sigmoid().unwrap(), &[0.5]);
    assert_data(&z.tanh().unwrap(), &[0.0]);
}

#[test]
fn bitwise_and_shifts() {
    let a = t(&[2], &[0b1100u8, 0b1010]);
    let b = t(&[2], &[0b1010u8, 0b1100]);
    assert_data(&a.bitand(&b).unwrap(), &[0b1000, 0b1000]);
    assert_data(&a.bitor(&b).unwrap(), &[0b1110, 0b1110]);
    assert_data(&a.bitxor(&b).unwrap(), &[0b0110, 0b0110]);
    assert_data(&a.shl(2).unwrap(), &[48, 40]);
    assert_data(&a.shr(1).unwrap(), &[6, 5]);
}

#[test]
fn comparisons_write_bool() {
    let a = t(&[3], &[1, 2, 3]);
    let b = t(&[3], &[1, 3, 2]);
    assert_data(&a.eq(&b).unwrap(), &[true, false, false]);
    assert_data(&a.ne(&b).unwrap(), &[false, true, true]);
    assert_data(&a.lt(&b).unwrap(), &[false, true, false]);
    assert_data(&a.le(&b).unwrap(), &[true, true, false]);
    assert_data(&a.gt(&b).unwrap(), &[false, false, true]);
    assert_data(&a.ge(&b).unwrap(), &[true, false, true]);
}

#[test]
fn predicates() {
    let a = t(&[3], &[f64::NAN, f64::INFINITY, 1.0]);
    assert_data(&a.is_nan().unwrap(), &[true, false, false]);
    assert_data(&a.is_finite().unwrap(), &[false, false, true]);
}

#[test]
fn cast() {
    let a = t(&[3], &[1i32, 2, 3]);
    let c: Tensor<f32, CpuParallel> = a.cast().unwrap();
    assert_data(&c, &[1.0, 2.0, 3.0]);
}

#[test]
fn select() {
    let cond = t(&[3], &[true, false, true]);
    let a = t(&[3], &[1, 2, 3]);
    let b = t(&[3], &[10, 20, 30]);
    let c = cond.select(&a, &b).unwrap();
    assert_data(&c, &[1, 20, 3]);
}

#[test]
fn inplace_ops() {
    let mut a = t(&[3], &[1, 2, 3]);
    let b = t(&[3], &[10, 20, 30]);
    a.add_(&b).unwrap();
    assert_data(&a, &[11, 22, 33]);

    let mut c = t(&[3], &[1, 2, 3]);
    c.mul_scalar_(2).unwrap();
    assert_data(&c, &[2, 4, 6]);
}

#[test]
fn assign_operators() {
    let mut a = t(&[3], &[1, 2, 3]);
    a += t(&[3], &[10, 20, 30]);
    assert_data(&a, &[11, 22, 33]);

    let mut b = t(&[3], &[1, 2, 3]);
    b *= 2;
    assert_data(&b, &[2, 4, 6]);
}

#[test]
fn inplace_broadcast() {
    let mut a = t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let b = t(&[3], &[10, 20, 30]);
    a.add_(&b).unwrap();
    assert_data(&a, &[11, 22, 33, 14, 25, 36]);
}

mod prop {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;

    fn small_f32() -> impl Strategy<Value = f32> {
        any::<i32>().prop_map(|x| (x % 100) as f32)
    }

    proptest! {
        #[test]
        fn add_matches_naive(a in vec(small_f32(), 6), b in vec(small_f32(), 6)) {
            let ta = t(&[2, 3], &a);
            let tb = t(&[2, 3], &b);
            let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
            prop_assert_eq!(ta.add(&tb).unwrap().to_vec(), expected);
        }

        #[test]
        fn broadcast_add_matches_naive(a in vec(small_f32(), 3), b in vec(small_f32(), 6)) {
            let ta = t(&[3], &a);
            let tb = t(&[2, 3], &b);
            let mut expected = Vec::with_capacity(6);
            for i in 0..2 {
                for j in 0..3 {
                    expected.push(a[j] + b[i * 3 + j]);
                }
            }
            prop_assert_eq!(ta.add(&tb).unwrap().to_vec(), expected);
        }
    }
}
