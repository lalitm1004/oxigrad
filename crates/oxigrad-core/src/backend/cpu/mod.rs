//! The CPU reference backend.
//!
//! [`Cpu`] stores everything in ordinary `Vec`s and runs every operation in
//! parallel via `rayon`. Elementwise ops take a contiguous fast path (simple
//! per-element loops the compiler auto-vectorizes) and a gather path for
//! arbitrary views. It is the reference implementation against which other
//! backends are checked, and the fallback for whatever a hardware backend does
//! not implement.

use rayon::prelude::*;

use crate::{
    backend::traits::{
        Backend, BackendDevice, CastOps, EqOps, FloatOps, FloatPredicateOps, IntegerOps,
        NumericOps, OrdOps, SelectOps, SignedOps,
    },
    dtype::traits::{Element, Float, FromCast, Integer, Numeric, Signed},
    layout::Layout,
};

/// The CPU backend. Zero-sized; all state lives in the buffers themselves.
#[derive(Debug)]
pub struct Cpu;

impl BackendDevice for Cpu {
    type Device = ();
}

impl<T: Element> Backend<T> for Cpu {
    type Storage = Vec<T>;

    fn from_slice(data: &[T], _device: &Self::Device) -> Self::Storage {
        data.to_vec()
    }

    fn full(value: T, len: usize, _device: &Self::Device) -> Self::Storage {
        vec![value; len]
    }

    fn to_vec(storage: &Self::Storage) -> Vec<T> {
        storage.clone()
    }

    fn len(storage: &Self::Storage) -> usize {
        storage.len()
    }

    fn compact(storage: &Self::Storage, layout: &Layout) -> Self::Storage {
        if layout.is_contiguous() {
            storage.clone()
        } else {
            let offsets: Vec<usize> = layout.offsets().collect();
            offsets.into_par_iter().map(|i| storage[i]).collect()
        }
    }
}

/// Maps a unary function over `a` in the row-major order of `al`.
///
/// A contiguous layout takes a flat fast path (a simple per-element loop the
/// compiler auto-vectorizes); other views gather through the layout's offsets.
/// Both paths run in parallel via `rayon`.
fn map<T: Element, U: Send>(a: &[T], al: &Layout, func: impl Fn(T) -> U + Sync) -> Vec<U> {
    if al.is_contiguous() {
        a.par_iter().map(|&x| func(x)).collect()
    } else {
        let offsets: Vec<usize> = al.offsets().collect();
        offsets.into_par_iter().map(|i| func(a[i])).collect()
    }
}

/// Maps a binary function over `a` and `b` in the (shared) row-major order of
/// their layouts. See [`map`] for the fast path and parallelism notes.
fn zip_map<T: Element, U: Send>(
    a: &[T],
    a_layout: &Layout,
    b: &[T],
    b_layout: &Layout,
    func: impl Fn(T, T) -> U + Sync,
) -> Vec<U> {
    if a_layout.is_contiguous() && b_layout.is_contiguous() {
        a.par_iter()
            .zip(b.par_iter())
            .map(|(&x, &y)| func(x, y))
            .collect()
    } else {
        let offsets: Vec<(usize, usize)> = a_layout.offsets().zip(b_layout.offsets()).collect();
        offsets
            .into_par_iter()
            .map(|(i, j)| func(a[i], b[j]))
            .collect()
    }
}

/// Applies a binary function in place: `a[i] = func(a[i], b[i])`, reading `b`
/// through `bl` (already broadcast to `a`'s shape). `a` must be contiguous.
fn inplace_map<T: Element>(a: &mut [T], b: &[T], bl: &Layout, func: impl Fn(T, T) -> T + Sync) {
    let offsets: Vec<usize> = bl.offsets().collect();
    a.par_iter_mut()
        .zip(offsets)
        .for_each(|(x, i)| *x = func(*x, b[i]));
}

/// Applies a scalar function in place: `a[i] = func(a[i], s)`.
fn inplace_map_scalar<T: Element>(a: &mut [T], s: T, func: impl Fn(T, T) -> T + Sync) {
    a.par_iter_mut().for_each(|x| *x = func(*x, s));
}

/// Decomposes a row-major linear index into a multi-index over `dims`.
fn unflatten(mut idx: usize, dims: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; dims.len()];
    for axis in (0..dims.len()).rev() {
        let d = dims[axis].max(1);
        coords[axis] = idx % d;
        idx /= d;
    }
    coords
}

/// Reduces `a` along `axes` by folding `combine` over the reduced axes, seeded
/// with `identity`. Returns the flat row-major result with those axes removed.
///
/// Parallelized with `rayon`: each worker folds into its own partial result
/// and the partials are combined, so the floating-point reduction order is not
/// guaranteed to match a sequential one.
fn reduce<T: Element>(
    a: &[T],
    al: &Layout,
    axes: &[usize],
    identity: T,
    combine: impl Fn(T, T) -> T + Sync,
) -> Vec<T> {
    let dims = al.shape().dims();
    let rank = dims.len();
    let is_reduced: Vec<bool> = (0..rank).map(|ax| axes.contains(&ax)).collect();

    // Reducing nothing is a row-major copy.
    if axes.is_empty() {
        return map(a, al, |x| x);
    }

    let out_dims: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter(|(ax, _)| !is_reduced[*ax])
        .map(|(_, &d)| d)
        .collect();

    let mut out_strides = vec![1usize; out_dims.len()];
    for i in (0..out_dims.len().saturating_sub(1)).rev() {
        out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
    }
    let out_size: usize = out_dims.iter().product();

    // Row-major strides of the input, used to decompose a linear index into
    // coordinates without allocating a temporary multi-index per element.
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank).rev().skip(1) {
        in_strides[i] = in_strides[i + 1] * dims[i + 1];
    }

    let offsets: Vec<usize> = al.offsets().collect();

    offsets
        .par_iter()
        .enumerate()
        .fold(
            || vec![identity; out_size],
            |mut acc, (linear, &offset)| {
                let mut bucket = 0usize;
                let mut oi = 0usize;
                for ax in 0..rank {
                    if !is_reduced[ax] {
                        let coord = (linear / in_strides[ax]) % dims[ax];
                        bucket += coord * out_strides[oi];
                        oi += 1;
                    }
                }
                acc[bucket] = combine(acc[bucket], a[offset]);
                acc
            },
        )
        .reduce(
            || vec![identity; out_size],
            |mut left, right| {
                for (l, r) in left.iter_mut().zip(right) {
                    *l = combine(*l, r);
                }
                left
            },
        )
}

impl<T: Numeric> NumericOps<T> for Cpu {
    fn add(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x + y)
    }

    fn sub(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x - y)
    }

    fn mul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x * y)
    }

    fn div(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x / y)
    }

    fn rem(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x % y)
    }

    fn min(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x.min(y))
    }

    fn max(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x.max(y))
    }

    fn clamp(a: &Self::Storage, al: &Layout, lo: T, hi: T) -> Self::Storage {
        map(a, al, |x| x.clamp(lo, hi))
    }

    fn add_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        map(a, al, |x| x + s)
    }

    fn sub_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        map(a, al, |x| x - s)
    }

    fn mul_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        map(a, al, |x| x * s)
    }

    fn div_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        map(a, al, |x| x / s)
    }

    fn add_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        inplace_map(a, b, bl, |x, y| x + y)
    }

    fn sub_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        inplace_map(a, b, bl, |x, y| x - y)
    }

    fn mul_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        inplace_map(a, b, bl, |x, y| x * y)
    }

    fn div_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        inplace_map(a, b, bl, |x, y| x / y)
    }

    fn rem_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        inplace_map(a, b, bl, |x, y| x % y)
    }

    fn add_scalar_inplace(a: &mut Self::Storage, s: T) {
        inplace_map_scalar(a, s, |x, y| x + y)
    }

    fn sub_scalar_inplace(a: &mut Self::Storage, s: T) {
        inplace_map_scalar(a, s, |x, y| x - y)
    }

    fn mul_scalar_inplace(a: &mut Self::Storage, s: T) {
        inplace_map_scalar(a, s, |x, y| x * y)
    }

    fn div_scalar_inplace(a: &mut Self::Storage, s: T) {
        inplace_map_scalar(a, s, |x, y| x / y)
    }

    fn sum(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        reduce(a, al, axes, T::ZERO, |x, y| x + y)
    }

    fn prod(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        reduce(a, al, axes, T::ONE, |x, y| x * y)
    }

    fn matmul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        let ad = al.shape().dims();
        let bd = bl.shape().dims();
        debug_assert!(ad.len() >= 2 && bd.len() >= 2, "matmul requires rank >= 2");

        let (m, k) = (ad[ad.len() - 2], ad[ad.len() - 1]);
        let n = bd[bd.len() - 1];
        let batch_dims = &ad[..ad.len() - 2];
        let batch = batch_dims.iter().product::<usize>();

        let mut out = vec![T::ZERO; batch * m * n];
        if out.is_empty() {
            return out;
        }

        if al.is_contiguous() && bl.is_contiguous() {
            // Fast path: both operands are row-major, so index flat slices
            // directly. The inner dot product is a simple loop the compiler
            // auto-vectorizes, and batches run in parallel.
            out.par_chunks_mut(m * n)
                .enumerate()
                .for_each(|(bi, chunk)| {
                    let a_base = bi * m * k;
                    let b_base = bi * k * n;
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = T::ZERO;
                            for p in 0..k {
                                acc += a[a_base + i * k + p] * b[b_base + p * n + j];
                            }
                            chunk[i * n + j] = acc;
                        }
                    }
                });
            out
        } else {
            // General path: gather through each operand's offsets, in parallel.
            (0..batch * m * n)
                .into_par_iter()
                .map(|idx| {
                    let bi = idx / (m * n);
                    let rem = idx % (m * n);
                    let i = rem / n;
                    let j = rem % n;
                    let prefix = unflatten(bi, batch_dims);
                    let mut acc = T::ZERO;
                    for p in 0..k {
                        let a_idx: Vec<usize> = prefix.iter().copied().chain([i, p]).collect();
                        let b_idx: Vec<usize> = prefix.iter().copied().chain([p, j]).collect();
                        acc += a[al.offset_of(&a_idx).expect("valid a index")]
                            * b[bl.offset_of(&b_idx).expect("valid b index")];
                    }
                    acc
                })
                .collect()
        }
    }
}

impl<T: Signed> SignedOps<T> for Cpu {
    fn neg(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, |x| -x)
    }

    fn abs(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Signed::abs)
    }

    fn signum(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Signed::signum)
    }
}

impl<T: Integer> IntegerOps<T> for Cpu {
    fn bitand(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x & y)
    }

    fn bitor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x | y)
    }

    fn bitxor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        zip_map(a, al, b, bl, |x, y| x ^ y)
    }

    fn shl(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage {
        map(a, al, |x| x << shift)
    }

    fn shr(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage {
        map(a, al, |x| x >> shift)
    }
}

impl<T: Float> FloatOps<T> for Cpu {
    fn sqrt(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::sqrt)
    }

    fn exp(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::exp)
    }

    fn ln(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::ln)
    }

    fn powi(a: &Self::Storage, al: &Layout, n: i32) -> Self::Storage {
        map(a, al, |x| x.powi(n))
    }

    fn powf(a: &Self::Storage, al: &Layout, n: T) -> Self::Storage {
        map(a, al, |x| x.powf(n))
    }

    fn floor(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::floor)
    }

    fn ceil(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::ceil)
    }

    fn round(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::round)
    }

    fn tanh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::tanh)
    }

    fn sinh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::sinh)
    }

    fn cosh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::cosh)
    }

    fn sin(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::sin)
    }

    fn cos(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::cos)
    }

    fn tan(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::tan)
    }

    fn log2(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::log2)
    }

    fn log10(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::log10)
    }

    fn exp2(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::exp2)
    }

    fn recip(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::recip)
    }

    fn ln_1p(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::ln_1p)
    }

    fn exp_m1(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::exp_m1)
    }

    fn rsqrt(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::rsqrt)
    }

    fn sigmoid(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, Float::sigmoid)
    }

    fn relu(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, |x| x.max(T::ZERO))
    }

    fn silu(a: &Self::Storage, al: &Layout) -> Self::Storage {
        map(a, al, |x| x * x.sigmoid())
    }

    fn leaky_relu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage {
        map(a, al, |x| if x > T::ZERO { x } else { x * alpha })
    }

    fn elu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage {
        map(a, al, |x| if x > T::ZERO { x } else { alpha * x.exp_m1() })
    }

    fn amax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        reduce(a, al, axes, T::NEG_INFINITY, |x, y| x.max(y))
    }

    fn mean(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        let dims = al.shape().dims();
        let count: usize = axes.iter().map(|&ax| dims[ax]).product();
        let sum = reduce(a, al, axes, T::ZERO, |x, y| x + y);
        let count_t = T::from_usize(count);
        sum.into_par_iter().map(|x| x / count_t).collect()
    }
}

impl<T: Element, U: FromCast<T>> CastOps<T, U> for Cpu {
    fn cast(a: &<Cpu as Backend<T>>::Storage, al: &Layout) -> <Cpu as Backend<U>>::Storage {
        map(a, al, U::from_cast)
    }
}

impl<T: Element> EqOps<T> for Cpu {
    fn eq(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x == y)
    }

    fn ne(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x != y)
    }
}

impl<T: Numeric> OrdOps<T> for Cpu {
    fn lt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x < y)
    }

    fn le(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x <= y)
    }

    fn gt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x > y)
    }

    fn ge(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        zip_map(a, al, b, bl, |x, y| x >= y)
    }
}

impl<T: Float> FloatPredicateOps<T> for Cpu {
    fn is_nan(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<bool>>::Storage {
        map(a, al, Float::is_nan)
    }

    fn is_finite(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        map(a, al, Float::is_finite)
    }
}

impl<T: Element> SelectOps<T> for Cpu {
    fn select(
        cond: &<Self as Backend<bool>>::Storage,
        cond_l: &Layout,
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<T>>::Storage {
        if cond_l.is_contiguous() && al.is_contiguous() && bl.is_contiguous() {
            cond.par_iter()
                .zip(a.par_iter())
                .zip(b.par_iter())
                .map(|((&c, &x), &y)| if c { x } else { y })
                .collect()
        } else {
            let offsets: Vec<(usize, usize, usize)> = cond_l
                .offsets()
                .zip(al.offsets())
                .zip(bl.offsets())
                .map(|((ci, ai), bi)| (ci, ai, bi))
                .collect();
            offsets
                .into_par_iter()
                .map(|(ci, ai, bi)| if cond[ci] { a[ai] } else { b[bi] })
                .collect()
        }
    }
}
