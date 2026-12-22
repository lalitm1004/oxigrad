//! Core runtime type system for oxigrad.

// `Cast::cast` collides with a method name that may be added to std in the
// future; the name is intentional, so opt out of the forward-compat lint.
#![allow(unstable_name_collisions)]

pub mod dtype;
