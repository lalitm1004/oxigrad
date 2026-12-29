//! Neural-network layers and containers built on the autograd engine.
//!
//! A [`Module`] is a parameterized function with a forward pass and access to
//! its trainable parameters. Layers like [`Linear`] implement it directly, and
//! [`Sequential`] composes them. Optimizers (see [`crate::optim`]) walk
//! [`Module::parameters_mut`] to update them.

use crate::backend::FloatOps;
use crate::dtype::traits::Float;
use crate::tensor::{Tensor, TensorResult};

mod linear;
mod sequential;

pub use linear::Linear;
pub use sequential::{ReLU, Sequential, Sigmoid, Tanh};

/// A differentiable module: a parameterized function with a forward pass and
/// access to its trainable parameters.
pub trait Module<T: Float, B: FloatOps<T>> {
    /// Runs the forward pass on `x`.
    fn forward(&self, x: &Tensor<T, B>) -> TensorResult<Tensor<T, B>>;

    /// The trainable (leaf) parameters, for inspection.
    fn parameters(&self) -> Vec<&Tensor<T, B>>;

    /// Mutable access to the trainable parameters, for the optimizer.
    fn parameters_mut(&mut self) -> Vec<&mut Tensor<T, B>>;
}

#[cfg(test)]
mod tests;
