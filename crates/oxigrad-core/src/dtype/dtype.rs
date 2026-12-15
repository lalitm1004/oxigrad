//! Runtime representation of an element type.
//!
//! Unlike the compile-time [`Dtype`](super::Dtype) trait hierarchy, [`DType`]
//! is a value that can be stored, compared, printed, and dispatched on — the
//! analogue of `torch.dtype`.

/// A concrete element type, mirroring the compile-time trait hierarchy as a
/// runtime value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl DType {
    /// The Rust type name for this element type.
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
            DType::U16 => "u16",
            DType::U32 => "u32",
            DType::U64 => "u64",
            DType::F32 => "f32",
            DType::F64 => "f64",
        }
    }

    /// The size in bytes of a single element of this type.
    pub fn size_of(self) -> usize {
        match self {
            DType::Bool => 1,
            DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 => 8,
        }
    }

    /// Whether this type is [`DType::Bool`].
    pub fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    /// Whether this type is an integer (`i8`..`i64` or `u8`..`u64`).
    pub fn is_integer(self) -> bool {
        matches!(
            self,
            DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
                | DType::U8
                | DType::U16
                | DType::U32
                | DType::U64
        )
    }

    /// Whether this type is signed (signed integers or floating point).
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::F32 | DType::F64
        )
    }

    /// Whether this type is an unsigned integer.
    pub fn is_unsigned(self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    /// Whether this type is floating point.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_correct() {
        let expected = [
            (DType::Bool, "bool"),
            (DType::I8, "i8"),
            (DType::I16, "i16"),
            (DType::I32, "i32"),
            (DType::I64, "i64"),
            (DType::U8, "u8"),
            (DType::U16, "u16"),
            (DType::U32, "u32"),
            (DType::U64, "u64"),
            (DType::F32, "f32"),
            (DType::F64, "f64"),
        ];

        for (dtype, name) in expected {
            assert_eq!(dtype.name(), name);
        }
    }

    #[test]
    fn sizes_are_correct() {
        assert_eq!(DType::Bool.size_of(), 1);

        assert_eq!(DType::I8.size_of(), 1);
        assert_eq!(DType::U8.size_of(), 1);

        assert_eq!(DType::I16.size_of(), 2);
        assert_eq!(DType::U16.size_of(), 2);

        assert_eq!(DType::I32.size_of(), 4);
        assert_eq!(DType::U32.size_of(), 4);
        assert_eq!(DType::F32.size_of(), 4);

        assert_eq!(DType::I64.size_of(), 8);
        assert_eq!(DType::U64.size_of(), 8);
        assert_eq!(DType::F64.size_of(), 8);
    }

    #[test]
    fn signed_integers_classify_correctly() {
        for dtype in [DType::I8, DType::I16, DType::I32, DType::I64] {
            assert!(dtype.is_integer());
            assert!(dtype.is_signed());
            assert!(!dtype.is_unsigned());
            assert!(!dtype.is_float());
            assert!(!dtype.is_bool());
        }
    }

    #[test]
    fn unsigned_integers_classify_correctly() {
        for dtype in [DType::U8, DType::U16, DType::U32, DType::U64] {
            assert!(dtype.is_integer());
            assert!(!dtype.is_signed());
            assert!(dtype.is_unsigned());
            assert!(!dtype.is_float());
            assert!(!dtype.is_bool());
        }
    }

    #[test]
    fn floats_classify_correctly() {
        for dtype in [DType::F32, DType::F64] {
            assert!(!dtype.is_integer());
            assert!(dtype.is_signed());
            assert!(!dtype.is_unsigned());
            assert!(dtype.is_float());
            assert!(!dtype.is_bool());
        }
    }

    #[test]
    fn bool_classifies_correctly() {
        assert!(DType::Bool.is_bool());
        assert!(!DType::Bool.is_integer());
        assert!(!DType::Bool.is_signed());
        assert!(!DType::Bool.is_unsigned());
        assert!(!DType::Bool.is_float());
    }
}
