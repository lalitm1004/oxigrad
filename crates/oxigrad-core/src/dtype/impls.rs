//! Concrete implementations of the compile-time trait hierarchy from
//! [`traits`](super::traits) for Rust's primitive element types.
//!
//! Each trait is applied through a small macro that maps a list of types to
//! shared boilerplate, forwarding each method to the corresponding inherent
//! method on the primitive - so rounding, overflow, and `NaN` behavior always
//! match `std`. Casting lives at the end: [`FromCast`] is an `N x N` relation
//! between types rather than a per-type capability, so it gets its own matrix
//! of impls generated with `as`.

use crate::dtype::DType;
use crate::dtype::traits::{
    Boolean, Cast, Element, Float, FromCast, Integer, Numeric, Signed, SignedInteger,
    UnsignedInteger,
};

/// Blanket: every [`Element`] can be cast, and the target decides how.
impl<T: Element> Cast for T {}

/// Casting a type to itself is always the identity conversion.
impl<T: Element> FromCast<T> for T {
    fn from_cast(value: T) -> Self {
        value
    }
}

/// Binds each primitive to its runtime [`DType`] tag. [`Element::SIZE`] is
/// derived automatically from [`DType::size_of`], so it cannot drift.
macro_rules! impl_element {
    ($($ty:ty => $dtype:ident),* $(,)?) => {
        $(
            impl Element for $ty {
                const DTYPE: DType = DType::$dtype;
            }
        )*
    };
}

/// Implements [`Boolean`] for `bool`, forwarding each logical operation to the
/// corresponding Rust operator.
macro_rules! impl_boolean {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Boolean for $ty {
                const FALSE: Self = false;
                const TRUE: Self = true;

                fn and(self, rhs: Self) -> Self {
                    self && rhs
                }
                fn or(self, rhs: Self) -> Self {
                    self || rhs
                }
                fn xor(self, rhs: Self) -> Self {
                    self ^ rhs
                }
                fn not(self) -> Self {
                    !self
                }
            }
        )*
    };
}

/// Implements [`Numeric`] for integer primitives: the identities plus
/// `min`/`max`/`clamp` via their total order ([`Ord`]).
macro_rules! impl_numeric_int {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Numeric for $ty {
                const ZERO: Self = 0 as Self;
                const ONE: Self = 1 as Self;

                fn min(self, rhs: Self) -> Self {
                    std::cmp::Ord::min(self, rhs)
                }
                fn max(self, rhs: Self) -> Self {
                    std::cmp::Ord::max(self, rhs)
                }
                fn clamp(self, lo: Self, hi: Self) -> Self {
                    std::cmp::Ord::clamp(self, lo, hi)
                }
                fn from_usize(n: usize) -> Self {
                    n as Self
                }
            }
        )*
    };
}

/// Implements [`Numeric`] for float primitives: the identities plus
/// `min`/`max`/`clamp` via their inherent methods, which follow IEEE
/// `minNum`/`maxNum` (ignoring `NaN`).
macro_rules! impl_numeric_float {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Numeric for $ty {
                const ZERO: Self = 0 as Self;
                const ONE: Self = 1 as Self;

                fn min(self, rhs: Self) -> Self {
                    self.min(rhs)
                }
                fn max(self, rhs: Self) -> Self {
                    self.max(rhs)
                }
                fn clamp(self, lo: Self, hi: Self) -> Self {
                    self.clamp(lo, hi)
                }
                fn from_usize(n: usize) -> Self {
                    n as Self
                }
            }
        )*
    };
}

/// Implements [`Signed`] for signed integers and floats. `abs` and `signum`
/// forward to the inherent methods; `is_positive`/`is_negative` compare
/// against [`Numeric::ZERO`] so that floats report `false` for `NaN` (every
/// comparison against `NaN` is `false`) without a float-specific impl.
macro_rules! impl_signed {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Signed for $ty {
                fn abs(self) -> Self {
                    self.abs()
                }
                fn signum(self) -> Self {
                    self.signum()
                }
                fn is_positive(self) -> bool {
                    self > Self::ZERO
                }
                fn is_negative(self) -> bool {
                    self < Self::ZERO
                }
            }
        )*
    };
}

/// Implements [`Integer`] for every integer primitive, forwarding to the
/// inherent bit-counting, `pow`, and checked-arithmetic methods. The bitwise
/// operators and `Ord`/`Eq` are supertrait bounds already provided by `std`.
macro_rules! impl_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Integer for $ty {
                const MIN: Self = <$ty>::MIN;
                const MAX: Self = <$ty>::MAX;
                const BITS: u32 = <$ty>::BITS;

                fn leading_zeros(self) -> u32 {
                    self.leading_zeros()
                }
                fn trailing_zeros(self) -> u32 {
                    self.trailing_zeros()
                }
                fn count_ones(self) -> u32 {
                    self.count_ones()
                }
                fn pow(self, exp: u32) -> Self {
                    self.pow(exp)
                }
                fn checked_add(self, rhs: Self) -> Option<Self> {
                    self.checked_add(rhs)
                }
                fn checked_sub(self, rhs: Self) -> Option<Self> {
                    self.checked_sub(rhs)
                }
                fn checked_mul(self, rhs: Self) -> Option<Self> {
                    self.checked_mul(rhs)
                }
                fn checked_div(self, rhs: Self) -> Option<Self> {
                    self.checked_div(rhs)
                }
                fn checked_rem(self, rhs: Self) -> Option<Self> {
                    self.checked_rem(rhs)
                }
            }
        )*
    };
}

/// Marks the signed half of [`Integer`]. No methods of its own; the capability
/// comes from the [`Signed`] supertrait.
macro_rules! impl_signed_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl SignedInteger for $ty {}
        )*
    };
}

/// Marks the unsigned half of [`Integer`]. Deliberately not [`Signed`], since
/// unsigned integers have no unary negation.
macro_rules! impl_unsigned_integer {
    ($($ty:ty),* $(,)?) => {
        $(
            impl UnsignedInteger for $ty {}
        )*
    };
}

/// Implements [`Float`] for `f32` and `f64`, forwarding to the inherent
/// transcendental and rounding methods. `min`/`max` ignore `NaN` (returning
/// the other operand) and `clamp` panics on `NaN` bounds, exactly as `std`.
macro_rules! impl_float {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Float for $ty {
                const EPSILON: Self = <$ty>::EPSILON;
                const MIN: Self = <$ty>::MIN;
                const MAX: Self = <$ty>::MAX;
                const INFINITY: Self = <$ty>::INFINITY;
                const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
                const NAN: Self = <$ty>::NAN;

                fn from_f64(n: f64) -> Self {
                    n as $ty
                }

                fn sqrt(self) -> Self {
                    self.sqrt()
                }
                fn exp(self) -> Self {
                    self.exp()
                }
                fn ln(self) -> Self {
                    self.ln()
                }
                fn powi(self, n: i32) -> Self {
                    self.powi(n)
                }
                fn powf(self, n: Self) -> Self {
                    self.powf(n)
                }
                fn floor(self) -> Self {
                    self.floor()
                }
                fn ceil(self) -> Self {
                    self.ceil()
                }
                fn round(self) -> Self {
                    self.round()
                }
                fn tanh(self) -> Self {
                    self.tanh()
                }
                fn sinh(self) -> Self {
                    self.sinh()
                }
                fn cosh(self) -> Self {
                    self.cosh()
                }
                fn sin(self) -> Self {
                    self.sin()
                }
                fn cos(self) -> Self {
                    self.cos()
                }
                fn tan(self) -> Self {
                    self.tan()
                }
                fn log2(self) -> Self {
                    self.log2()
                }
                fn log10(self) -> Self {
                    self.log10()
                }
                fn exp2(self) -> Self {
                    self.exp2()
                }
                fn recip(self) -> Self {
                    self.recip()
                }
                fn ln_1p(self) -> Self {
                    self.ln_1p()
                }
                fn exp_m1(self) -> Self {
                    self.exp_m1()
                }
                fn is_finite(self) -> bool {
                    self.is_finite()
                }
                fn is_nan(self) -> bool {
                    self.is_nan()
                }
            }
        )*
    };
}

/// Implements [`FromCast`] from one source type to a list of target types
/// using Rust's built-in `as` casts, inheriting its truncation, saturation,
/// and precision-loss semantics. The source itself is omitted from each
/// list: identity conversions are already covered by the blanket
/// `FromCast<T> for T` implementation above, and restating them here would
/// conflict with it.
macro_rules! impl_from_cast {
    ($src:ty => $($dst:ty),* $(,)?) => {
        $(
            impl FromCast<$src> for $dst {
                fn from_cast(value: $src) -> Self {
                    value as $dst
                }
            }
        )*
    };
}

/// Implements [`FromCast`] from `bool` to every integer primitive via `as`,
/// which maps `false` to `0` and `true` to `1`.
macro_rules! impl_from_cast_bool {
    ($($dst:ty),* $(,)?) => {
        $(
            impl FromCast<bool> for $dst {
                fn from_cast(value: bool) -> Self {
                    value as $dst
                }
            }
        )*
    };
}

/// Implements [`FromCast`] from `bool` to `f32`/`f64`. Rust has no `as` cast
/// from `bool` to float, so the value is routed through `u8` (`0`/`1`) first.
macro_rules! impl_from_cast_bool_float {
    ($($dst:ty),* $(,)?) => {
        $(
            impl FromCast<bool> for $dst {
                fn from_cast(value: bool) -> Self {
                    value as u8 as $dst
                }
            }
        )*
    };
}

impl_element! {
    bool => BOOL,

    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,

    u8 => U8,
    u16 => U16,
    u32 => U32,
    u64 => U64,

    f32 => F32,
    f64 => F64,
}

impl_boolean! { bool }

impl_numeric_int! { i8, i16, i32, i64, u8, u16, u32, u64 }
impl_numeric_float! { f32, f64 }

impl_signed! {
    i8, i16, i32, i64,
    f32, f64,
}

impl_integer! {
    i8, i16, i32, i64,
    u8, u16, u32, u64,
}

impl_signed_integer! { i8, i16, i32, i64 }
impl_unsigned_integer! { u8, u16, u32, u64 }

impl_float! { f32, f64 }

impl_from_cast! { i8  => i16, i32, i64, u8, u16, u32, u64, f32, f64 }
impl_from_cast! { i16 => i8, i32, i64, u8, u16, u32, u64, f32, f64 }
impl_from_cast! { i32 => i8, i16, i64, u8, u16, u32, u64, f32, f64 }
impl_from_cast! { i64 => i8, i16, i32, u8, u16, u32, u64, f32, f64 }
impl_from_cast! { u8  => i8, i16, i32, i64, u16, u32, u64, f32, f64 }
impl_from_cast! { u16 => i8, i16, i32, i64, u8, u32, u64, f32, f64 }
impl_from_cast! { u32 => i8, i16, i32, i64, u8, u16, u64, f32, f64 }
impl_from_cast! { u64 => i8, i16, i32, i64, u8, u16, u32, f32, f64 }
impl_from_cast! { f32 => i8, i16, i32, i64, u8, u16, u32, u64, f64 }
impl_from_cast! { f64 => i8, i16, i32, i64, u8, u16, u32, u64, f32 }

impl_from_cast_bool! { i8, i16, i32, i64, u8, u16, u32, u64 }
impl_from_cast_bool_float! { f32, f64 }
