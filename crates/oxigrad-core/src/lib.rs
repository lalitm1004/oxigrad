//! Core runtime types for oxigrad.
//!
//! This crate is the foundation for oxigrad's tensor and autograd layers. It
//! provides the building blocks:
//!
//! - [`dtype`]: the compile-time and runtime representations of the scalar
//!   types a tensor can hold, plus a handrolled cast matrix between them.
//! - [`layout`]: the [`layout::Layout`] view descriptor that maps a tensor's
//!   logical elements onto a flat buffer via a shape, strides, and an offset.
//! - [`backend`]: the traits decoupling tensor operations from the hardware
//!   that runs them, plus the parallel [`backend::cpu::CpuParallel`] reference backend.
//! - [`tensor`]: the [`tensor::Tensor`] type that ties a layout to a backend
//!   buffer.
//! - [`autograd`]: reverse-mode differentiation via a computation
//!   [`autograd::Graph`].

// `Cast::cast` collides with a method name that may be added to std in the
// future; the name is intentional, so opt out of the forward-compat lint.
#![allow(unstable_name_collisions)]

pub mod autograd;
pub mod backend;
pub mod dtype;
pub mod layout;
pub mod nn;
pub mod optim;
pub mod tensor;
