//! Fully-connected (linear) layer.

use rand::Rng;

use crate::backend::FloatOps;
use crate::dtype::traits::Float;
use crate::tensor::{Tensor, TensorResult};

use super::Module;

/// A fully-connected layer: `y = x @ W + b`, with weight `W` of shape
/// `[in_features, out_features]` and bias `b` of shape `[out_features]`.
pub struct Linear<T: Float, B: FloatOps<T>> {
    weight: Tensor<T, B>,
    bias: Tensor<T, B>,
}

impl<T: Float, B: FloatOps<T>> Linear<T, B> {
    /// Creates a layer with He-uniform weight init (`U(-b, b)`,
    /// `b = sqrt(6 / in_features)`) and zero bias.
    pub fn new(
        in_features: usize,
        out_features: usize,
        device: B::Device,
        rng: &mut impl Rng,
    ) -> TensorResult<Self> {
        let bound = (6.0 / in_features as f64).sqrt();
        let n = in_features * out_features;
        let weight_data: Vec<T> = (0..n)
            .map(|_| T::from_f64(rng.gen_range(-bound..bound)))
            .collect();

        let weight = Tensor::new(&weight_data, &[in_features, out_features], device.clone())?
            .requires_grad(true);
        let bias = Tensor::full(T::ZERO, &[out_features], device)?.requires_grad(true);

        Ok(Self { weight, bias })
    }
}

impl<T: Float, B: FloatOps<T>> Module<T, B> for Linear<T, B> {
    fn forward(&self, x: &Tensor<T, B>) -> TensorResult<Tensor<T, B>> {
        let y = x.matmul(&self.weight)?;
        y.add(&self.bias)
    }

    fn parameters(&self) -> Vec<&Tensor<T, B>> {
        vec![&self.weight, &self.bias]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor<T, B>> {
        vec![&mut self.weight, &mut self.bias]
    }
}
