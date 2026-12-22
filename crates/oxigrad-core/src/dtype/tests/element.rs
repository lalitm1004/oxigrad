//! Tests for the [`Element`] trait's binding to the runtime [`DType`] tag.

use crate::dtype::DType;
use crate::dtype::traits::Element;

#[test]
fn dtype_agrees_with_size() {
    macro_rules! check {
        ($($ty:ty => $dtype:ident),* $(,)?) => {
            $(
                assert_eq!(<$ty as Element>::DTYPE, DType::$dtype);
                assert_eq!(<$ty as Element>::SIZE, std::mem::size_of::<$ty>());
                assert_eq!(
                    <$ty as Element>::DTYPE.size_of(),
                    std::mem::size_of::<$ty>()
                );
            )*
        };
    }

    check! {
        bool => BOOL,
        i8 => I8, i16 => I16, i32 => I32, i64 => I64,
        u8 => U8, u16 => U16, u32 => U32, u64 => U64,
        f32 => F32, f64 => F64,
    }
}
