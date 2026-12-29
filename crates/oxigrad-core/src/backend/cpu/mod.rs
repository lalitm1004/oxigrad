//! The CPU reference backends.
//!
//! [`CpuParallel`] and [`CpuSequential`] both store everything in ordinary
//! `Vec`s. The former runs every operation in parallel via `rayon`; the latter
//! runs them single-threaded. Elementwise ops take a contiguous fast path
//! (simple per-element loops the compiler auto-vectorizes) and a gather path
//! for arbitrary views. They are the reference implementations against which
//! other backends are checked, and the fallback for whatever a hardware backend
//! does not implement.

use std::fmt::Debug;
use std::marker::PhantomData;

use rayon::prelude::*;

use crate::{
    backend::traits::{
        Backend, BackendDevice, CastOps, EqOps, FloatOps, FloatPredicateOps, IntegerOps,
        NumericOps, OrdOps, SelectOps, SignedOps,
    },
    dtype::traits::{Element, Float, FromCast, Integer, Numeric, Signed},
    layout::Layout,
};

mod sealed {
    pub trait Sealed {}
}

/// Compile-time parallelism mode for a [`CpuBackend`]: how the backend iterates
/// over its buffers.
#[doc(hidden)]
pub trait Mode: sealed::Sealed + Copy + Debug {
    /// Elementwise map over a plain contiguous slice.
    fn map_flat<T: Element, U: Send>(a: &[T], f: impl Fn(T) -> U + Sync) -> Vec<U>;

    /// Elementwise map in the row-major order of `al`.
    fn map<T: Element, U: Send>(a: &[T], al: &Layout, f: impl Fn(T) -> U + Sync) -> Vec<U>;

    /// Elementwise binary map over two layouts.
    fn zip_map<T: Element, U: Send>(
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
        f: impl Fn(T, T) -> U + Sync,
    ) -> Vec<U>;

    /// In-place binary map: `a[i] = f(a[i], b[i])`.
    fn inplace_map<T: Element>(a: &mut [T], b: &[T], bl: &Layout, f: impl Fn(T, T) -> T + Sync);

    /// In-place scalar map: `a[i] = f(a[i], s)`.
    fn inplace_map_scalar<T: Element>(a: &mut [T], s: T, f: impl Fn(T, T) -> T + Sync);

    /// Reduction along `axes`, seeded with `identity`.
    fn reduce<T: Element>(
        a: &[T],
        al: &Layout,
        axes: &[usize],
        identity: T,
        combine: impl Fn(T, T) -> T + Sync,
    ) -> Vec<T>;

    /// Gathers a (possibly non-contiguous) view into a contiguous buffer.
    fn compact<T: Element>(storage: &[T], layout: &Layout) -> Vec<T>;

    /// Batched matrix multiplication.
    fn matmul<T: Numeric>(a: &[T], al: &Layout, b: &[T], bl: &Layout) -> Vec<T>;

    /// Ternary select: `cond ? a : b`.
    fn select<T: Element>(
        cond: &[bool],
        cond_l: &Layout,
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
    ) -> Vec<T>;
}

/// Parallel iteration via `rayon`.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Parallel;

impl sealed::Sealed for Parallel {}

/// Sequential (single-threaded) iteration.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Sequential;

impl sealed::Sealed for Sequential {}

impl Mode for Parallel {
    fn map_flat<T: Element, U: Send>(a: &[T], f: impl Fn(T) -> U + Sync) -> Vec<U> {
        a.par_iter().map(|&x| f(x)).collect()
    }

    fn map<T: Element, U: Send>(a: &[T], al: &Layout, f: impl Fn(T) -> U + Sync) -> Vec<U> {
        if al.is_contiguous() {
            Self::map_flat(a, f)
        } else {
            let offsets: Vec<usize> = al.offsets().collect();
            offsets.into_par_iter().map(|i| f(a[i])).collect()
        }
    }

    fn zip_map<T: Element, U: Send>(
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
        f: impl Fn(T, T) -> U + Sync,
    ) -> Vec<U> {
        if al.is_contiguous() && bl.is_contiguous() {
            a.par_iter()
                .zip(b.par_iter())
                .map(|(&x, &y)| f(x, y))
                .collect()
        } else {
            let offsets: Vec<(usize, usize)> = al.offsets().zip(bl.offsets()).collect();
            offsets
                .into_par_iter()
                .map(|(i, j)| f(a[i], b[j]))
                .collect()
        }
    }

    fn inplace_map<T: Element>(a: &mut [T], b: &[T], bl: &Layout, f: impl Fn(T, T) -> T + Sync) {
        let offsets: Vec<usize> = bl.offsets().collect();
        a.par_iter_mut()
            .zip(offsets)
            .for_each(|(x, i)| *x = f(*x, b[i]));
    }

    fn inplace_map_scalar<T: Element>(a: &mut [T], s: T, f: impl Fn(T, T) -> T + Sync) {
        a.par_iter_mut().for_each(|x| *x = f(*x, s));
    }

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

        if axes.is_empty() {
            return Self::map(a, al, |x| x);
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

    fn compact<T: Element>(storage: &[T], layout: &Layout) -> Vec<T> {
        if layout.is_contiguous() {
            storage.to_vec()
        } else {
            let offsets: Vec<usize> = layout.offsets().collect();
            offsets.into_par_iter().map(|i| storage[i]).collect()
        }
    }

    fn matmul<T: Numeric>(a: &[T], al: &Layout, b: &[T], bl: &Layout) -> Vec<T> {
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

    fn select<T: Element>(
        cond: &[bool],
        cond_l: &Layout,
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
    ) -> Vec<T> {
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

impl Mode for Sequential {
    fn map_flat<T: Element, U: Send>(a: &[T], f: impl Fn(T) -> U + Sync) -> Vec<U> {
        a.iter().map(|&x| f(x)).collect()
    }

    fn map<T: Element, U: Send>(a: &[T], al: &Layout, f: impl Fn(T) -> U + Sync) -> Vec<U> {
        if al.is_contiguous() {
            Self::map_flat(a, f)
        } else {
            let offsets: Vec<usize> = al.offsets().collect();
            offsets.into_iter().map(|i| f(a[i])).collect()
        }
    }

    fn zip_map<T: Element, U: Send>(
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
        f: impl Fn(T, T) -> U + Sync,
    ) -> Vec<U> {
        if al.is_contiguous() && bl.is_contiguous() {
            a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect()
        } else {
            let offsets: Vec<(usize, usize)> = al.offsets().zip(bl.offsets()).collect();
            offsets.into_iter().map(|(i, j)| f(a[i], b[j])).collect()
        }
    }

    fn inplace_map<T: Element>(a: &mut [T], b: &[T], bl: &Layout, f: impl Fn(T, T) -> T + Sync) {
        let offsets: Vec<usize> = bl.offsets().collect();
        a.iter_mut()
            .zip(offsets)
            .for_each(|(x, i)| *x = f(*x, b[i]));
    }

    fn inplace_map_scalar<T: Element>(a: &mut [T], s: T, f: impl Fn(T, T) -> T + Sync) {
        a.iter_mut().for_each(|x| *x = f(*x, s));
    }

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

        if axes.is_empty() {
            return Self::map(a, al, |x| x);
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

        let mut in_strides = vec![1usize; rank];
        for i in (0..rank).rev().skip(1) {
            in_strides[i] = in_strides[i + 1] * dims[i + 1];
        }

        let offsets: Vec<usize> = al.offsets().collect();

        let mut acc = vec![identity; out_size];
        for (linear, &offset) in offsets.iter().enumerate() {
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
        }
        acc
    }

    fn compact<T: Element>(storage: &[T], layout: &Layout) -> Vec<T> {
        if layout.is_contiguous() {
            storage.to_vec()
        } else {
            let offsets: Vec<usize> = layout.offsets().collect();
            offsets.into_iter().map(|i| storage[i]).collect()
        }
    }

    fn matmul<T: Numeric>(a: &[T], al: &Layout, b: &[T], bl: &Layout) -> Vec<T> {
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
            for (bi, chunk) in out.chunks_mut(m * n).enumerate() {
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
            }
            out
        } else {
            (0..batch * m * n)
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

    fn select<T: Element>(
        cond: &[bool],
        cond_l: &Layout,
        a: &[T],
        al: &Layout,
        b: &[T],
        bl: &Layout,
    ) -> Vec<T> {
        if cond_l.is_contiguous() && al.is_contiguous() && bl.is_contiguous() {
            cond.iter()
                .zip(a.iter())
                .zip(b.iter())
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
                .into_iter()
                .map(|(ci, ai, bi)| if cond[ci] { a[ai] } else { b[bi] })
                .collect()
        }
    }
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

/// A CPU backend whose parallelism is chosen at compile time by `M`.
#[derive(Debug, Clone, Copy)]
pub struct CpuBackend<M: Mode>(PhantomData<M>);

/// The parallel CPU backend, running ops on `rayon`'s thread pool.
pub type CpuParallel = CpuBackend<Parallel>;

/// The sequential CPU backend, running ops single-threaded.
pub type CpuSequential = CpuBackend<Sequential>;

/// Backward-compatible alias for [`CpuParallel`].
pub type Cpu = CpuParallel;

impl<M: Mode> BackendDevice for CpuBackend<M> {
    type Device = ();
}

impl<T: Element, M: Mode> Backend<T> for CpuBackend<M> {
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
        M::compact(storage, layout)
    }
}

impl<T: Numeric, M: Mode> NumericOps<T> for CpuBackend<M> {
    fn add(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x + y)
    }

    fn sub(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x - y)
    }

    fn mul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x * y)
    }

    fn div(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x / y)
    }

    fn rem(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x % y)
    }

    fn min(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x.min(y))
    }

    fn max(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x.max(y))
    }

    fn clamp(a: &Self::Storage, al: &Layout, lo: T, hi: T) -> Self::Storage {
        M::map(a, al, |x| x.clamp(lo, hi))
    }

    fn add_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        M::map(a, al, |x| x + s)
    }

    fn sub_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        M::map(a, al, |x| x - s)
    }

    fn mul_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        M::map(a, al, |x| x * s)
    }

    fn div_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage {
        M::map(a, al, |x| x / s)
    }

    fn add_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        M::inplace_map(a, b, bl, |x, y| x + y)
    }

    fn sub_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        M::inplace_map(a, b, bl, |x, y| x - y)
    }

    fn mul_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        M::inplace_map(a, b, bl, |x, y| x * y)
    }

    fn div_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        M::inplace_map(a, b, bl, |x, y| x / y)
    }

    fn rem_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout) {
        M::inplace_map(a, b, bl, |x, y| x % y)
    }

    fn add_scalar_inplace(a: &mut Self::Storage, s: T) {
        M::inplace_map_scalar(a, s, |x, y| x + y)
    }

    fn sub_scalar_inplace(a: &mut Self::Storage, s: T) {
        M::inplace_map_scalar(a, s, |x, y| x - y)
    }

    fn mul_scalar_inplace(a: &mut Self::Storage, s: T) {
        M::inplace_map_scalar(a, s, |x, y| x * y)
    }

    fn div_scalar_inplace(a: &mut Self::Storage, s: T) {
        M::inplace_map_scalar(a, s, |x, y| x / y)
    }

    fn sum(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        M::reduce(a, al, axes, T::ZERO, |x, y| x + y)
    }

    fn prod(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        M::reduce(a, al, axes, T::ONE, |x, y| x * y)
    }

    fn matmul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::matmul(a, al, b, bl)
    }
}

impl<T: Signed, M: Mode> SignedOps<T> for CpuBackend<M> {
    fn neg(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, |x| -x)
    }

    fn abs(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Signed::abs)
    }

    fn signum(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Signed::signum)
    }
}

impl<T: Integer, M: Mode> IntegerOps<T> for CpuBackend<M> {
    fn bitand(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x & y)
    }

    fn bitor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x | y)
    }

    fn bitxor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage {
        M::zip_map(a, al, b, bl, |x, y| x ^ y)
    }

    fn shl(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage {
        M::map(a, al, |x| x << shift)
    }

    fn shr(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage {
        M::map(a, al, |x| x >> shift)
    }
}

impl<T: Float, M: Mode> FloatOps<T> for CpuBackend<M> {
    fn sqrt(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::sqrt)
    }

    fn exp(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::exp)
    }

    fn ln(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::ln)
    }

    fn powi(a: &Self::Storage, al: &Layout, n: i32) -> Self::Storage {
        M::map(a, al, |x| x.powi(n))
    }

    fn powf(a: &Self::Storage, al: &Layout, n: T) -> Self::Storage {
        M::map(a, al, |x| x.powf(n))
    }

    fn floor(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::floor)
    }

    fn ceil(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::ceil)
    }

    fn round(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::round)
    }

    fn tanh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::tanh)
    }

    fn sinh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::sinh)
    }

    fn cosh(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::cosh)
    }

    fn sin(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::sin)
    }

    fn cos(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::cos)
    }

    fn tan(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::tan)
    }

    fn log2(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::log2)
    }

    fn log10(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::log10)
    }

    fn exp2(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::exp2)
    }

    fn recip(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::recip)
    }

    fn ln_1p(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::ln_1p)
    }

    fn exp_m1(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::exp_m1)
    }

    fn rsqrt(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::rsqrt)
    }

    fn sigmoid(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, Float::sigmoid)
    }

    fn relu(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, |x| x.max(T::ZERO))
    }

    fn silu(a: &Self::Storage, al: &Layout) -> Self::Storage {
        M::map(a, al, |x| x * x.sigmoid())
    }

    fn leaky_relu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage {
        M::map(a, al, |x| if x > T::ZERO { x } else { x * alpha })
    }

    fn elu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage {
        M::map(a, al, |x| if x > T::ZERO { x } else { alpha * x.exp_m1() })
    }

    fn amax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        M::reduce(a, al, axes, T::NEG_INFINITY, |x, y| x.max(y))
    }

    fn mean(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage {
        let dims = al.shape().dims();
        let count: usize = axes.iter().map(|&ax| dims[ax]).product();
        let sum = M::reduce(a, al, axes, T::ZERO, |x, y| x + y);
        let count_t = T::from_usize(count);
        M::map_flat(&sum, |x| x / count_t)
    }
}

impl<T: Element, U: FromCast<T>, M: Mode> CastOps<T, U> for CpuBackend<M> {
    fn cast(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<U>>::Storage {
        M::map(a, al, U::from_cast)
    }
}

impl<T: Element, M: Mode> EqOps<T> for CpuBackend<M> {
    fn eq(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x == y)
    }

    fn ne(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x != y)
    }
}

impl<T: Numeric, M: Mode> OrdOps<T> for CpuBackend<M> {
    fn lt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x < y)
    }

    fn le(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x <= y)
    }

    fn gt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x > y)
    }

    fn ge(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::zip_map(a, al, b, bl, |x, y| x >= y)
    }
}

impl<T: Float, M: Mode> FloatPredicateOps<T> for CpuBackend<M> {
    fn is_nan(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<bool>>::Storage {
        M::map(a, al, Float::is_nan)
    }

    fn is_finite(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
    ) -> <Self as Backend<bool>>::Storage {
        M::map(a, al, Float::is_finite)
    }
}

impl<T: Element, M: Mode> SelectOps<T> for CpuBackend<M> {
    fn select(
        cond: &<Self as Backend<bool>>::Storage,
        cond_l: &Layout,
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<T>>::Storage {
        M::select(cond, cond_l, a, al, b, bl)
    }
}
