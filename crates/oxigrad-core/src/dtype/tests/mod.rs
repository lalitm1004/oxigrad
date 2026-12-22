//! Unit tests for the `dtype` module, one submodule per trait and concern.
//!
//! These are colocated in-module tests rather than a top-level `tests/`
//! integration target: the dtype traits are crate-internal building blocks
//! that happen to be `pub` so the rest of the crate can use them, and
//! in-module tests can later reach `pub(crate)` helpers that an integration
//! test could not.

mod boolean;
mod cast;
mod dtype;
mod element;
mod float;
mod integer;
mod numeric;
mod signed;
