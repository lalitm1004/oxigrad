//! Optimizers that update trainable parameters in place.
//!
//! An optimizer walks a set of mutable parameter references (see
//! [`crate::nn::Module::parameters_mut`]), reads each gradient, and writes back
//! an updated value. Each updated parameter is detached and re-marked as a
//! leaf, so the next forward pass builds a fresh computation graph and
//! gradients do not accumulate across steps.

use crate::backend::{CastOps, FloatOps, OrdOps};
use crate::dtype::traits::Float;
use crate::tensor::{Tensor, TensorResult};

/// Stochastic gradient descent with a fixed learning rate.
///
/// The update is `p -= lr * grad(p)`, applied to every parameter that has a
/// gradient this step.
pub struct Sgd<T: Float> {
    lr: T,
}

impl<T: Float> Sgd<T> {
    /// Creates an SGD optimizer with learning rate `lr`.
    pub fn new(lr: T) -> Self {
        Self { lr }
    }

    /// Performs one step over `params`.
    pub fn step<B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>>(
        &self,
        params: &mut [&mut Tensor<T, B>],
    ) -> TensorResult<()> {
        for p in params.iter_mut() {
            let Some(grad) = p.grad() else {
                continue;
            };
            let scaled = grad.mul_scalar(self.lr)?;
            let detached = p.detach();
            let updated = detached.sub(&scaled)?;
            **p = updated.requires_grad(true);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
