//! Concrete implementations of the trait hierarchy for primitive types.
//!
//! The impls are purely mechanical (one trait per type across the hierarchy),
//! so macros collapse the boilerplate. The [`Float`] bodies delegate to each
//! type's inherent method, which is safe because Rust resolves inherent
//! methods before trait methods (no infinite recursion).

use super::{DType, Dtype, Float, Integer, Numeric};

macro_rules! impl_dtype {
    ($($t:ty => $variant:ident),* $(,)?) => {
        $(
            impl Dtype for $t {
                const DTYPE: DType = DType::$variant;
            }
        )*
    };
}

macro_rules! impl_numeric {
    ($($t:ty),* $(,)?) => {
        $(
            impl Numeric for $t {}
        )*
    };
}

macro_rules! impl_integer {
    ($($t:ty),* $(,)?) => {
        $(
            impl Integer for $t {}
        )*
    };
}

macro_rules! impl_float {
    ($($t:ty),* $(,)?) => {
        $(
            impl Float for $t {
                fn exp(self) -> Self {
                    self.exp()
                }

                fn ln(self) -> Self {
                    self.ln()
                }

                fn sqrt(self) -> Self {
                    self.sqrt()
                }

                fn powi(self, n: i32) -> Self {
                    self.powi(n)
                }

                fn powf(self, n: Self) -> Self {
                    self.powf(n)
                }

                fn abs(self) -> Self {
                    self.abs()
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

                fn min(self, other: Self) -> Self {
                    self.min(other)
                }

                fn max(self, other: Self) -> Self {
                    self.max(other)
                }

                fn signum(self) -> Self {
                    self.signum()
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

impl_dtype! {
    bool => Bool,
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

impl_numeric!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);
impl_integer!(i8, i16, i32, i64, u8, u16, u32, u64);
impl_float!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_constants_map_to_correct_variants() {
        assert_eq!(<bool as Dtype>::DTYPE, DType::Bool);
        assert_eq!(<i8 as Dtype>::DTYPE, DType::I8);
        assert_eq!(<i16 as Dtype>::DTYPE, DType::I16);
        assert_eq!(<i32 as Dtype>::DTYPE, DType::I32);
        assert_eq!(<i64 as Dtype>::DTYPE, DType::I64);
        assert_eq!(<u8 as Dtype>::DTYPE, DType::U8);
        assert_eq!(<u16 as Dtype>::DTYPE, DType::U16);
        assert_eq!(<u32 as Dtype>::DTYPE, DType::U32);
        assert_eq!(<u64 as Dtype>::DTYPE, DType::U64);
        assert_eq!(<f32 as Dtype>::DTYPE, DType::F32);
        assert_eq!(<f64 as Dtype>::DTYPE, DType::F64);
    }

    // Compile-time proofs that each tier is satisfied for the intended types.
    fn assert_dtype<T: Dtype>() {}
    fn assert_numeric<T: Numeric>() {}
    fn assert_integer<T: Integer>() {}
    fn assert_float<T: Float>() {}

    #[test]
    fn bool_is_dtype_only() {
        assert_dtype::<bool>();
    }

    #[test]
    fn integer_types_are_integer() {
        assert_integer::<i8>();
        assert_integer::<i16>();
        assert_integer::<i32>();
        assert_integer::<i64>();
        assert_integer::<u8>();
        assert_integer::<u16>();
        assert_integer::<u32>();
        assert_integer::<u64>();
    }

    #[test]
    fn float_types_are_float() {
        assert_float::<f32>();
        assert_float::<f64>();
    }

    #[test]
    fn numeric_covers_ints_and_floats() {
        assert_numeric::<i32>();
        assert_numeric::<u64>();
        assert_numeric::<f32>();
        assert_numeric::<f64>();
    }

    #[test]
    fn float_methods_delegate_to_std() {
        assert_eq!(Float::exp(1.0f64), 1.0f64.exp());
        assert_eq!(Float::ln(1.0f64), 0.0f64);
        assert_eq!(Float::sqrt(4.0f32), 2.0f32);
        assert_eq!(Float::powi(2.0f64, 10), 1024.0f64);
        assert_eq!(Float::powf(4.0f64, 0.5), 2.0f64);
        assert_eq!(Float::abs(-3.0f32), 3.0f32);
        assert_eq!(Float::floor(1.7f64), 1.0f64);
        assert_eq!(Float::ceil(1.2f64), 2.0f64);
        assert_eq!(Float::round(1.5f64), 2.0f64);
        assert_eq!(Float::min(3.0f32, 2.0f32), 2.0f32);
        assert_eq!(Float::max(3.0f32, 2.0f32), 3.0f32);
        assert_eq!(Float::signum(-7.0f64), -1.0f64);

        assert!(Float::is_finite(1.0f32));
        assert!(!Float::is_finite(f64::INFINITY));
        assert!(Float::is_nan(f32::NAN));
        assert!(!Float::is_nan(0.0f32));
    }
}
