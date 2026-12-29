//! Compile-time trait hierarchy for tensor element types.
//!
//! The hierarchy mirrors the runtime [`DType`] tags with layered trait
//! bounds, so generic code can require exactly the operations it needs:
//!
//! ```text
//! Element                    any storable type
//! ├── Boolean                bool
//! └── Numeric                arithmetic (+ - * / %)
//!     ├── Integer             bit ops, MIN/MAX/BITS
//!     │   ├── SignedInteger    = Integer + Signed   (i8..i64)
//!     │   └── UnsignedInteger  = Integer only        (u8..u64)
//!     └── Signed              cross-cutting: Neg, abs, signum
//!         └── Float            = Signed + transcendentals (f32, f64)
//! ```
//!
//! `Signed` sits beside `Integer` rather than under it, since both signed
//! integers and floats implement it while unsigned integers don't, and
//! floats aren't integers at all.

use std::{
    fmt::Debug,
    ops::{
        Add, AddAssign, BitAnd, BitOr, BitXor, Div, DivAssign, Mul, MulAssign, Neg, Not, Rem,
        RemAssign, Shl, Shr, Sub, SubAssign,
    },
};

use crate::dtype::DType;

/// Base storage tier: any type that can be stored as a tensor's element.
///
/// Requires only what's needed to hold a value and bridge it to a runtime
/// [`DType`]. Arithmetic bounds live on [`Numeric`] and below.
pub trait Element: Debug + Copy + PartialEq + Send + Sync + 'static {
    /// The runtime [`DType`] variant corresponding to this type.
    const DTYPE: DType;
    /// The size in bytes of a single element, derived from [`DType::size_of`].
    const SIZE: usize = Self::DTYPE.size_of();
}

/// Enables converting a value of `Self` into any other [`Element`] type that
/// implements [`FromCast`] for it.
///
/// Blanket-implemented for every [`Element`]; the real work happens in
/// [`FromCast`] impls.
pub trait Cast: Element {
    /// Converts `self` into `U`, via `U`'s [`FromCast<Self>`] impl.
    fn cast<U: FromCast<Self>>(self) -> U {
        U::from_cast(self)
    }
}

/// Defines how to construct `Self` from a value of type `T`.
///
/// Implemented once per ordered pair of concrete types (e.g. `i32 -> f32`),
/// plus a blanket identity impl (`T -> T`) below.
pub trait FromCast<T: Element>: Element {
    /// Converts `value` into `Self`.
    fn from_cast(value: T) -> Self;
}

/// Boolean tier: logical operations, no arithmetic.
pub trait Boolean: Element {
    /// The boolean "false" value.
    const FALSE: Self;
    /// The boolean "true" value.
    const TRUE: Self;

    fn and(self, rhs: Self) -> Self;

    fn or(self, rhs: Self) -> Self;

    fn xor(self, rhs: Self) -> Self;

    fn not(self) -> Self;
}

/// Arithmetic tier: the core numeric operations shared by every integer and
/// float type (`+ - * / %` and their assigning forms).
pub trait Numeric:
    Element
    + Cast
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + RemAssign
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;

    /// Whether `self` equals [`Numeric::ZERO`].
    fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    /// The smaller of `self` and `rhs`.
    ///
    /// For floats this is IEEE `minNum` (ignores `NaN`); for integers it is
    /// the total order.
    fn min(self, rhs: Self) -> Self;

    /// The larger of `self` and `rhs`. See [`Numeric::min`] for `NaN`
    /// semantics.
    fn max(self, rhs: Self) -> Self;

    /// Clamps `self` to `[lo, hi]`. Panics if `lo > hi` (and, for floats, if
    /// either bound is `NaN`), matching `std`.
    fn clamp(self, lo: Self, hi: Self) -> Self;

    /// Converts a host `usize` count into `Self`.
    ///
    /// Used to turn element counts into element values (for example the divisor
    /// of a mean). For floats this is exact for counts up to 2^24 (`f32`) or
    /// 2^53 (`f64`); for integers it truncates like `as`.
    fn from_usize(n: usize) -> Self;
}

/// Cross-cutting tier for types that can be negative: signed integers and
/// floats. Deliberately not a subtrait of [`Integer`], since [`Float`] needs
/// it too and unsigned integers must not implement it.
pub trait Signed: Numeric + Neg<Output = Self> {
    fn abs(self) -> Self;

    /// `-1`, `0`, or `1` (or an equivalent, type-specific encoding of sign).
    fn signum(self) -> Self;

    /// Whether `self` is strictly greater than zero.
    ///
    /// Required rather than derived: for [`Float`], NaN must independently
    /// report both this and [`Signed::is_negative`] as `false`, which a
    /// shared formula can't guarantee.
    fn is_positive(self) -> bool;

    /// Whether `self` is strictly less than zero. See [`Signed::is_positive`]
    /// for why this is required rather than derived.
    fn is_negative(self) -> bool;
}

/// Integer tier: adds bitwise operations, ordering, and integer bounds.
/// Deliberately excludes [`Neg`]: unsigned integers have no unary negation,
/// so that bound lives on [`Signed`] instead, implemented only by the signed
/// half via [`SignedInteger`].
pub trait Integer:
    Numeric
    + Ord
    + Eq
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
{
    const MIN: Self;
    const MAX: Self;
    /// The bit width of the type (e.g. `32` for `i32`).
    const BITS: u32;

    fn leading_zeros(self) -> u32;

    fn trailing_zeros(self) -> u32;

    fn count_ones(self) -> u32;

    fn pow(self, exp: u32) -> Self;

    /// Checked addition. Returns `None` on overflow.
    fn checked_add(self, rhs: Self) -> Option<Self>;

    /// Checked subtraction. Returns `None` on overflow.
    fn checked_sub(self, rhs: Self) -> Option<Self>;

    /// Checked multiplication. Returns `None` on overflow.
    fn checked_mul(self, rhs: Self) -> Option<Self>;

    /// Checked division. Returns `None` on overflow or division by zero.
    fn checked_div(self, rhs: Self) -> Option<Self>;

    /// Checked remainder. Returns `None` on overflow or division by zero.
    fn checked_rem(self, rhs: Self) -> Option<Self>;
}

/// Marker for the signed half of [`Integer`] (`i8..i64`), letting generic
/// code require both bit ops and sign without pulling in [`Float`].
pub trait SignedInteger: Integer + Signed {}

/// Marker for the unsigned half of [`Integer`] (`u8..u64`).
pub trait UnsignedInteger: Integer {}

/// Float tier: full floating-point math, required for autograd and nn ops.
pub trait Float: Signed {
    /// The smallest positive value such that `1.0 + EPSILON != 1.0`.
    const EPSILON: Self;
    /// The smallest finite value.
    const MIN: Self;
    /// The largest finite value.
    const MAX: Self;

    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;

    /// Constructs `Self` from an `f64`, truncating like `as`. Used to bridge
    /// host-side constants (for example an integer power exponent) into `Self`.
    fn from_f64(n: f64) -> Self;

    fn sqrt(self) -> Self;

    fn exp(self) -> Self;

    fn ln(self) -> Self;

    fn powi(self, n: i32) -> Self;

    fn powf(self, n: Self) -> Self;

    fn floor(self) -> Self;

    fn ceil(self) -> Self;

    fn round(self) -> Self;

    fn tanh(self) -> Self;

    fn sinh(self) -> Self;

    fn cosh(self) -> Self;

    fn sin(self) -> Self;

    fn cos(self) -> Self;

    fn tan(self) -> Self;

    fn log2(self) -> Self;

    fn log10(self) -> Self;

    fn exp2(self) -> Self;

    fn recip(self) -> Self;

    fn ln_1p(self) -> Self;

    fn exp_m1(self) -> Self;

    /// `1 / sqrt(self)`, a common normalization step.
    fn rsqrt(self) -> Self {
        Self::ONE / self.sqrt()
    }

    /// The logistic sigmoid `1 / (1 + exp(-self))`.
    fn sigmoid(self) -> Self {
        Self::ONE / (Self::ONE + (-self).exp())
    }

    /// `true` unless `self` is infinite or NaN.
    fn is_finite(self) -> bool;

    fn is_nan(self) -> bool;
}
