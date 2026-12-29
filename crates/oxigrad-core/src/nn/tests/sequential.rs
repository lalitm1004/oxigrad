//! Tests for sequential and activation modules.

use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::backend::cpu::CpuParallel;
use crate::nn::{Linear, Module, ReLU, Sequential, Sigmoid};
use crate::tensor::Tensor;

#[test]
fn sequential_forward_and_parameters() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut model = Sequential::<f64, CpuParallel>::new()
        .push(Linear::new(3, 4, (), &mut rng).unwrap())
        .push(ReLU)
        .push(Linear::new(4, 2, (), &mut rng).unwrap())
        .push(Sigmoid);

    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3], ()).unwrap();
    let y = model.forward(&x).unwrap();
    assert_eq!(y.shape().dims(), vec![1, 2]);

    // Two linear layers, two parameters each.
    assert_eq!(model.parameters().len(), 4);
    assert_eq!(model.parameters_mut().len(), 4);
}

#[test]
fn sequential_backward_reaches_all_params() {
    let mut rng = StdRng::seed_from_u64(4);
    let model = Sequential::<f64, CpuParallel>::new()
        .push(Linear::new(3, 4, (), &mut rng).unwrap())
        .push(ReLU)
        .push(Linear::new(4, 1, (), &mut rng).unwrap());

    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3], ())
        .unwrap()
        .requires_grad(true);

    let y = model.forward(&x).unwrap();
    y.sum(&[0, 1]).unwrap().backward().unwrap();

    for p in model.parameters() {
        assert!(p.grad().is_some());
    }
    assert!(x.grad().is_some());
}
