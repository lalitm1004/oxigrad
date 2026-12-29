//! Composable containers and parameterless activation modules.

use crate::backend::FloatOps;
use crate::dtype::traits::Float;
use crate::tensor::{Tensor, TensorResult};

use super::Module;

/// A stack of modules applied in order.
pub struct Sequential<T: Float, B: FloatOps<T>> {
    layers: Vec<Box<dyn Module<T, B>>>,
}

impl<T: Float, B: FloatOps<T>> Sequential<T, B> {
    /// Creates an empty stack.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Appends a layer, consuming `self` for chaining.
    pub fn push(self, layer: impl Module<T, B> + 'static) -> Self {
        let mut layers = self.layers;
        layers.push(Box::new(layer));
        Self { layers }
    }
}

impl<T: Float, B: FloatOps<T>> Default for Sequential<T, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Float, B: FloatOps<T>> Module<T, B> for Sequential<T, B> {
    fn forward(&self, x: &Tensor<T, B>) -> TensorResult<Tensor<T, B>> {
        let mut out = x.clone();
        for layer in &self.layers {
            out = layer.forward(&out)?;
        }
        Ok(out)
    }

    fn parameters(&self) -> Vec<&Tensor<T, B>> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor<T, B>> {
        self.layers
            .iter_mut()
            .flat_map(|l| l.parameters_mut())
            .collect()
    }
}

macro_rules! activation {
    ($name:ident, $method:ident, $doc:literal) => {
        #[doc = $doc]
        pub struct $name;

        impl<T: Float, B: FloatOps<T>> Module<T, B> for $name {
            fn forward(&self, x: &Tensor<T, B>) -> TensorResult<Tensor<T, B>> {
                x.$method()
            }

            fn parameters(&self) -> Vec<&Tensor<T, B>> {
                Vec::new()
            }

            fn parameters_mut(&mut self) -> Vec<&mut Tensor<T, B>> {
                Vec::new()
            }
        }
    };
}

activation!(ReLU, relu, "Rectified linear unit activation.");
activation!(Sigmoid, sigmoid, "Logistic sigmoid activation.");
activation!(Tanh, tanh, "Hyperbolic tangent activation.");
