//! Backend abstraction: the traits that decouple tensor operations from the
//! hardware that runs them.
//!
//! A *backend* is a zero-sized marker type (for example
//! [`CpuParallel`](crate::backend::cpu::CpuParallel) and its single-threaded
//! sibling [`CpuSequential`](crate::backend::cpu::CpuSequential))
//! that implements the backend traits once per element tier it supports. A GPU
//! backend might implement [`FloatOps`] only for `f32` and nothing for `i64`,
//! while the CPU reference backends implement every tier for every element
//! type.

pub mod cpu;
pub mod cuda;
pub mod traits;

pub use traits::{
    Backend, BackendDevice, CastOps, EqOps, FloatOps, FloatPredicateOps, IntegerOps, NumericOps,
    OrdOps, SelectOps, SignedOps,
};

#[cfg(test)]
mod tests;
