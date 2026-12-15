//! Compile-time trait hierarchy for tensor element types.
//!
//! The hierarchy is layered so that progressively stronger operations require
//! progressively stronger bounds:
//!
//! ```text
//! Dtype     storage tier    any storable element type
//! ├── bool  (leaf)          no arithmetic, just storage
//! └── Numeric               arithmetic tier
//!     ├── Integer           bit ops, integer bounds
//!     └── Float             full floating-point math (autograd-ready)
//! ```

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, Sub, SubAssign};

use num_traits::{FloatConst, NumCast, One, PrimInt, Zero};

use super::DType;

/// Base storage tier: any type that can be stored as a tensor's element.
///
/// Requires only the properties needed to hold a value in storage and bridge
/// it to a runtime [`DType`]. Bounds for arithmetic live on [`Numeric`].
pub trait Dtype: Copy + Clone + Debug + PartialEq + Send + Sync + 'static {
    /// The runtime [`DType`] variant corresponding to this type.
    const DTYPE: DType;
}

/// Arithmetic tier: supports the core numeric operations.
///
/// Deliberately excludes [`Neg`]: Rust's unsigned integers (`u8`..`u64`) have
/// no unary negation, so requiring it here would lock them out of the
/// arithmetic tier. Negation lives instead on [`Float`].
pub trait Numeric:
    Dtype
    + Zero
    + One
    + PartialOrd
    + NumCast
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Rem<Output = Self>
{
}

/// Integer tier: adds bitwise operations and integer bounds.
pub trait Integer: Numeric + PrimInt {}

/// Float tier: full floating-point math, required for autograd.
pub trait Float: Numeric + Neg<Output = Self> + FloatConst {
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn powf(self, n: Self) -> Self;
    fn abs(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn signum(self) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
}
