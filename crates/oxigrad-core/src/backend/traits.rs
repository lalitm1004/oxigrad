//! Backend traits: the interface between generic tensor code and whatever
//! hardware actually stores and computes on the data.
//!
//! A *backend* is a zero-sized marker type (for example [`CpuParallel`](super::cpu::CpuParallel))
//! that implements these traits once per element tier it supports. A GPU
//! backend might implement [`FloatOps`] only for `f32`, say, and nothing for
//! `i64`, while the CPU reference backend implements every tier for every
//! element type.
//!
//! # The trait hierarchy
//!
//! The homogeneous tiers mirror the `dtype` hierarchy one for one:
//!
//! ```text
//! Backend<T>             storage and device management, for any Element
//! └── NumericOps<T>       arithmetic, reductions, ordering, scalar ops
//!     ├── SignedOps<T>     unary neg / abs / signum
//!     │   └── FloatOps<T>      transcendentals, rounding, mean
//!     └── IntegerOps<T>    bitwise ops
//! ```
//!
//! The *heterogeneous* tiers (`T` in, `U` out) sit beside them, each taking
//! two element parameters:
//!
//! ```text
//! CastOps<T, U>            cast (T in, U out)
//! EqOps<T>                 equality (T in, bool out)
//! OrdOps<T>                ordering (T in, bool out)
//! FloatPredicateOps<T>     is_nan / is_finite (T in, bool out)
//! SelectOps<T>             masked select (bool + T in, T out)
//! ```
//!
//! [`SignedOps`] and [`IntegerOps`] are siblings, mirroring [`Signed`] and
//! [`Integer`] in the dtype hierarchy: `f32` needs `SignedOps` without being
//! an integer, and `u32` needs `IntegerOps` without ever being signed.
//!
//! # The precondition contract
//!
//! Every method here assumes the tensor layer has already done the work of
//! [`Layout`]: shapes are checked, all operands are broadcast to a common
//! shape via [`Layout::broadcast_pair`], and the output's shape is whatever
//! the tensor layer decides. A backend method never returns a
//! [`LayoutError`](crate::layout::LayoutError) and never re-validates shapes;
//! it reads whatever offsets the given [`Layout`]s produce and writes a flat,
//! contiguous, row-major result. If a precondition is violated, that is a bug
//! in the tensor layer, not something a backend needs to defend against.

use std::fmt::Debug;

use crate::dtype::traits::{Element, Float, Integer, Numeric, Signed};
use crate::layout::Layout;

/// Device identity, shared across element types.
///
/// A backend's device type does not depend on the element type `T`, so it
/// lives on this non-generic parent trait rather than on [`Backend`]. This is
/// what lets a `Tensor<bool, B>` and a `Tensor<f32, B>` share a single
/// `Device` type.
pub trait BackendDevice: Debug {
    /// Which piece of hardware a buffer lives on (`()` for CPU, a GPU handle
    /// for a GPU backend). Buffers on different devices cannot be combined.
    type Device: Clone + Debug + PartialEq;
}

/// Base tier: storage and device management for a single element type `T`.
///
/// Implemented once per element type a backend supports. [`Backend::Storage`]
/// is the concrete buffer type (`Vec<T>` for CPU, a device handle for a GPU
/// backend) and [`BackendDevice::Device`] identifies the device a buffer lives
/// on.
pub trait Backend<T: Element>: BackendDevice {
    /// The concrete buffer type. Required to be `Send` (so a parallel backend
    /// such as a rayon-based CPU backend can move buffers across threads),
    /// `Debug` (so `Tensor` can derive `Debug` through its `Arc`), and `Clone`
    /// (so in-place ops can `Arc::make_mut`).
    type Storage: Send + Debug + Clone;

    /// Copies `data` into a new buffer on `device`.
    fn from_slice(data: &[T], device: &Self::Device) -> Self::Storage;

    /// Fills a new buffer of `len` elements with `value`, on `device`.
    fn full(value: T, len: usize, device: &Self::Device) -> Self::Storage;

    /// Copies a buffer's contents back to the host as a `Vec`.
    fn to_vec(storage: &Self::Storage) -> Vec<T>;

    /// The number of elements the underlying buffer holds (not the logical
    /// shape, since one buffer may back several views).
    fn len(storage: &Self::Storage) -> usize;

    /// Materializes a view into a fresh, contiguous buffer: reads `storage`
    /// through `layout` in row-major order and writes a new buffer with no
    /// gaps or non-trivial strides. Used whenever an op needs a linear memory
    /// mapping it does not have, for example before a copy-requiring reshape.
    fn compact(storage: &Self::Storage, layout: &Layout) -> Self::Storage;
}

/// Arithmetic tier: elementwise `+ - * / %`, reductions, ordering, and scalar
/// ops, for every [`Numeric`] type.
pub trait NumericOps<T: Numeric>: Backend<T> {
    /// Elementwise addition. Both operands share a shape on entry (the tensor
    /// layer has already broadcast them); the result is row-major contiguous
    /// with that shape.
    fn add(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise subtraction. Same contract as [`add`](Self::add).
    fn sub(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise multiplication. Same contract as [`add`](Self::add).
    fn mul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise division. Same contract as [`add`](Self::add).
    fn div(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise remainder. Same contract as [`add`](Self::add).
    fn rem(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise minimum. For floats this ignores `NaN` (IEEE `minNum`); for
    /// integers it is the total order.
    fn min(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise maximum. Same `NaN` semantics as [`min`](Self::min).
    fn max(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise clamp to `[lo, hi]`. Panics if `lo > hi` (and, for floats,
    /// on `NaN` bounds), matching `std`.
    fn clamp(a: &Self::Storage, al: &Layout, lo: T, hi: T) -> Self::Storage;

    /// Adds the scalar `s` to every element.
    fn add_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Subtracts the scalar `s` from every element.
    fn sub_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Multiplies every element by the scalar `s`.
    fn mul_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// Divides every element by the scalar `s`.
    fn div_scalar(a: &Self::Storage, al: &Layout, s: T) -> Self::Storage;

    /// In-place elementwise addition: `a[i] = a[i] + b[i]`, where `b` is read
    /// through `bl` (already broadcast to `a`'s shape). `a` must be contiguous.
    fn add_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place elementwise subtraction. Same contract as [`add_inplace`](Self::add_inplace).
    fn sub_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place elementwise multiplication. Same contract as [`add_inplace`](Self::add_inplace).
    fn mul_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place elementwise division. Same contract as [`add_inplace`](Self::add_inplace).
    fn div_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place elementwise remainder. Same contract as [`add_inplace`](Self::add_inplace).
    fn rem_inplace(a: &mut Self::Storage, b: &Self::Storage, bl: &Layout);

    /// In-place `a[i] += s`.
    fn add_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a[i] -= s`.
    fn sub_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a[i] *= s`.
    fn mul_scalar_inplace(a: &mut Self::Storage, s: T);

    /// In-place `a[i] /= s`.
    fn div_scalar_inplace(a: &mut Self::Storage, s: T);

    /// Sums along `axes`, which the tensor layer has already validated as
    /// in-bounds and deduplicated. `axes` may be empty (a no-op copy) up to
    /// every axis (a scalar result).
    ///
    /// Returns the flat, row-major result with the reduced axes removed; the
    /// tensor layer builds the output [`Layout`] and reinserts size-1 axes if
    /// `keepdim` was requested.
    fn sum(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Multiplies along `axes`. Same contract as [`sum`](Self::sum).
    fn prod(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Matrix multiplication. `al`/`bl` describe `[..., m, k]` and `[..., k, n]`
    /// (batch dims already checked equal); returns the flat `[..., m, n]`
    /// result. Both operands must have rank at least 2.
    fn matmul(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;
}

/// Sign-related unary ops, for [`Signed`] types (signed integers and floats).
///
/// Sits beside [`IntegerOps`] rather than under it, mirroring [`Signed`]'s
/// place in the dtype hierarchy: `f32` needs this without being an integer,
/// and `u32` is an integer without ever needing it.
pub trait SignedOps<T: Signed>: NumericOps<T> {
    /// Elementwise unary negation.
    fn neg(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise absolute value.
    fn abs(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise signum.
    fn signum(a: &Self::Storage, al: &Layout) -> Self::Storage;
}

/// Bitwise ops, for [`Integer`] types.
pub trait IntegerOps<T: Integer>: NumericOps<T> {
    /// Elementwise bitwise and. Same contract as [`NumericOps::add`].
    fn bitand(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise bitwise or. Same contract as [`NumericOps::add`].
    fn bitor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise bitwise xor. Same contract as [`NumericOps::add`].
    fn bitxor(a: &Self::Storage, al: &Layout, b: &Self::Storage, bl: &Layout) -> Self::Storage;

    /// Elementwise left shift by `shift` bits.
    fn shl(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage;

    /// Elementwise right shift by `shift` bits.
    fn shr(a: &Self::Storage, al: &Layout, shift: u32) -> Self::Storage;
}

/// Transcendental, rounding, and statistical ops, for [`Float`] types.
///
/// `: SignedOps<T>` rather than `: NumericOps<T>`, since every [`Float`] is
/// also [`Signed`] in the dtype hierarchy: a backend cannot claim this without
/// also supplying `neg`/`abs`/`signum`.
pub trait FloatOps<T: Float>: SignedOps<T> {
    /// Elementwise square root.
    fn sqrt(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise natural exponential.
    fn exp(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise natural logarithm.
    fn ln(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise power with an integer exponent.
    fn powi(a: &Self::Storage, al: &Layout, n: i32) -> Self::Storage;

    /// Elementwise power with a same-typed exponent.
    fn powf(a: &Self::Storage, al: &Layout, n: T) -> Self::Storage;

    /// Elementwise floor.
    fn floor(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise ceiling.
    fn ceil(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise round (half away from zero).
    fn round(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic tangent.
    fn tanh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic sine.
    fn sinh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise hyperbolic cosine.
    fn cosh(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise sine.
    fn sin(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise cosine.
    fn cos(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise tangent.
    fn tan(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise base-2 logarithm.
    fn log2(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise base-10 logarithm.
    fn log10(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `2^x`.
    fn exp2(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise reciprocal (`1 / x`).
    fn recip(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `ln(1 + x)`, accurate near zero.
    fn ln_1p(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `exp(x) - 1`, accurate near zero.
    fn exp_m1(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `1 / sqrt(x)`.
    fn rsqrt(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))`.
    fn sigmoid(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise rectified linear unit `max(x, 0)`.
    fn relu(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise `x * sigmoid(x)` (SiLU / Swish).
    fn silu(a: &Self::Storage, al: &Layout) -> Self::Storage;

    /// Elementwise leaky ReLU: `x` for positive inputs, `alpha * x` otherwise.
    fn leaky_relu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage;

    /// Elementwise ELU: `x` for positive inputs, `alpha * (exp(x) - 1)`
    /// otherwise.
    fn elu(a: &Self::Storage, al: &Layout, alpha: T) -> Self::Storage;

    /// Maximum along `axes`. Same contract as [`NumericOps::sum`].
    fn amax(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;

    /// Arithmetic mean along `axes`. Same contract as [`NumericOps::sum`].
    fn mean(a: &Self::Storage, al: &Layout, axes: &[usize]) -> Self::Storage;
}

/// Cross-type cast: reads `T`, writes `U`.
///
/// This is the prototype for *heterogeneous* ("two-type") operations, where
/// the output element type differs from the input. It reads the `T` storage of
/// [`Backend<T>`] and produces the `U` storage of [`Backend<U>`].
pub trait CastOps<T: Element, U: Element>: Backend<T> + Backend<U> {
    /// Casts every element of `a` from `T` to `U`, in row-major order.
    fn cast(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<U>>::Storage;
}

/// Elementwise equality, writing `bool`. For every [`Element`] type, since
/// equality needs only [`PartialEq`] (which `bool` satisfies too).
pub trait EqOps<T: Element>: Backend<T> + Backend<bool> {
    /// Elementwise equality. Same contract as [`NumericOps::add`].
    fn eq(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise inequality.
    fn ne(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Elementwise ordering comparisons, writing `bool`. For every [`Numeric`]
/// type (which is [`PartialOrd`]).
///
/// `: EqOps<T>` because ordering presupposes equality, mirroring how [`Ord`]
/// builds on [`PartialEq`].
pub trait OrdOps<T: Numeric>: EqOps<T> {
    /// Elementwise less-than.
    fn lt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise less-than-or-equal.
    fn le(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise greater-than.
    fn gt(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;

    /// Elementwise greater-than-or-equal.
    fn ge(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Float predicates, writing `bool`.
pub trait FloatPredicateOps<T: Float>: Backend<T> + Backend<bool> {
    /// `true` where the element is `NaN`.
    fn is_nan(a: &<Self as Backend<T>>::Storage, al: &Layout) -> <Self as Backend<bool>>::Storage;

    /// `true` where the element is neither infinite nor `NaN`.
    fn is_finite(
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
    ) -> <Self as Backend<bool>>::Storage;
}

/// Masked select: picks `a` where `cond` is true, `b` otherwise.
pub trait SelectOps<T: Element>: Backend<T> + Backend<bool> {
    /// All three operands share a shape on entry (already broadcast). Returns
    /// the row-major contiguous result.
    fn select(
        cond: &<Self as Backend<bool>>::Storage,
        cond_l: &Layout,
        a: &<Self as Backend<T>>::Storage,
        al: &Layout,
        b: &<Self as Backend<T>>::Storage,
        bl: &Layout,
    ) -> <Self as Backend<T>>::Storage;
}
