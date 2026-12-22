//! Tests for the runtime [`DType`] enum.

use crate::dtype::DType;

#[test]
fn size_of_and_bits() {
    assert_eq!(DType::BOOL.size_of(), 1);
    assert_eq!(DType::I8.size_of(), 1);
    assert_eq!(DType::I16.size_of(), 2);
    assert_eq!(DType::I32.size_of(), 4);
    assert_eq!(DType::I64.size_of(), 8);
    assert_eq!(DType::U8.size_of(), 1);
    assert_eq!(DType::U16.size_of(), 2);
    assert_eq!(DType::U32.size_of(), 4);
    assert_eq!(DType::U64.size_of(), 8);
    assert_eq!(DType::F32.size_of(), 4);
    assert_eq!(DType::F64.size_of(), 8);

    assert_eq!(DType::BOOL.bits(), 8);
    assert_eq!(DType::I16.bits(), 16);
    assert_eq!(DType::F32.bits(), 32);
    assert_eq!(DType::F64.bits(), 64);
}

#[test]
fn classification() {
    assert!(DType::BOOL.is_bool());
    assert!(!DType::BOOL.is_integer());
    assert!(!DType::BOOL.is_float());

    assert!(DType::I32.is_integer());
    assert!(DType::I32.is_signed());
    assert!(!DType::I32.is_unsigned());
    assert!(!DType::I32.is_float());

    assert!(DType::U32.is_integer());
    assert!(!DType::U32.is_signed());
    assert!(DType::U32.is_unsigned());

    assert!(DType::F32.is_float());
    assert!(DType::F32.is_signed());
    assert!(!DType::F32.is_integer());
    assert!(!DType::F32.is_unsigned());
}

#[test]
fn name_and_display() {
    assert_eq!(DType::BOOL.name(), "bool");
    assert_eq!(DType::I32.name(), "i32");
    assert_eq!(DType::U8.name(), "u8");
    assert_eq!(DType::F64.name(), "f64");

    assert_eq!(DType::F32.to_string(), "f32");
}
