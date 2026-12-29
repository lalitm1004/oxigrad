//! Tests for the SGD optimizer.

use crate::backend::cpu::CpuParallel;
use crate::optim::Sgd;
use crate::tensor::Tensor;

#[test]
fn sgd_step_updates_param() {
    let mut x = Tensor::<f64, CpuParallel>::new(&[2.0], &[1], ())
        .unwrap()
        .requires_grad(true);
    let target = Tensor::<f64, CpuParallel>::new(&[0.0], &[1], ()).unwrap();

    // mse = (2 - 0)^2 = 4; grad = 2 * (2 - 0) = 4.
    x.mse(&target).unwrap().backward().unwrap();

    Sgd::<f64>::new(0.1).step(&mut [&mut x]).unwrap();

    // x = 2 - 0.1 * 4 = 1.6.
    assert!((x.to_vec()[0] - 1.6).abs() < 1e-9);
    assert!(x.is_tracked());
}

#[test]
fn sgd_step_detaches_for_next_iteration() {
    // Two steps must not accumulate gradients: each step starts fresh.
    let mut x = Tensor::<f64, CpuParallel>::new(&[2.0], &[1], ())
        .unwrap()
        .requires_grad(true);
    let target = Tensor::<f64, CpuParallel>::new(&[0.0], &[1], ()).unwrap();
    let sgd = Sgd::<f64>::new(0.1);

    for _ in 0..2 {
        x.mse(&target).unwrap().backward().unwrap();
        sgd.step(&mut [&mut x]).unwrap();
    }

    // After two steps of `x -= 0.1 * 2x`: 2 -> 1.6 -> 1.28.
    assert!((x.to_vec()[0] - 1.28).abs() < 1e-9);
}
