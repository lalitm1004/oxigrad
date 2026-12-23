//! Runtime representation of an element type.
//!
//! Unlike the compile-time [`Element`](traits::Element) trait hierarchy,
//! [`DType`] is a value that can be stored, compared, printed, and dispatched
//! on at runtime - the analogue of `torch.dtype`. Every [`Element`](traits::Element) impl
//! carries its corresponding `DType` as an associated constant, so the two
//! stay in sync by construction.

mod impls;
pub mod traits;

/// A concrete element type, mirroring the compile-time trait hierarchy as a
/// runtime value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BOOL,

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
    /// The size in bytes of a single element of this type.
    pub const fn size_of(self) -> usize {
        match self {
            Self::BOOL | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// The bit width of a single element of this type.
    pub const fn bits(self) -> usize {
        self.size_of() * 8
    }

    /// Whether this type is [`DType::BOOL`].
    pub const fn is_bool(self) -> bool {
        matches!(self, Self::BOOL)
    }

    /// Whether this type is an integer (`I8`..`I64` or `U8`..`U64`).
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    /// Whether this type is signed (signed integers or floating point).
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F32 | Self::F64
        )
    }

    /// Whether this type is an unsigned integer.
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Whether this type is floating point.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// The Rust type name for this element type.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BOOL => "bool",

            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",

            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",

            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

/// Formats as the Rust type name (e.g. `f32`), same as [`DType::name`].
impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests;
