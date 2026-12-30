//! Tests for the linear layer.

use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::backend::cpu::CpuParallel;
use crate::nn::{Linear, Module};
use crate::tensor::Tensor;

#[test]
fn linear_forward_shape() {
    let mut rng = StdRng::seed_from_u64(0);
    let layer = Linear::<f64, CpuParallel>::new(3, 2, (), &mut rng).unwrap();
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3], ()).unwrap();
    let y = layer.forward(&x).unwrap();
    assert_eq!(y.shape().dims(), vec![1, 2]);
}

#[test]
fn linear_parameters_are_tracked() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut layer = Linear::<f64, CpuParallel>::new(3, 2, (), &mut rng).unwrap();

    let params = layer.parameters();
    assert_eq!(params.len(), 2);
    assert!(params[0].is_tracked());
    assert!(params[1].is_tracked());

    let mut_params = layer.parameters_mut();
    assert_eq!(mut_params.len(), 2);
}

#[test]
fn linear_backward_reaches_params_and_input() {
    let mut rng = StdRng::seed_from_u64(2);
    let layer = Linear::<f64, CpuParallel>::new(3, 1, (), &mut rng).unwrap();
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3], ())
        .unwrap()
        .requires_grad(true);

    let y = layer.forward(&x).unwrap();
    y.sum(&[0, 1]).unwrap().backward().unwrap();

    assert!(x.grad().is_some());
    assert!(layer.parameters()[0].grad().is_some());
    assert!(layer.parameters()[1].grad().is_some());
}
