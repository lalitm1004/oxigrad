//! Trains a small MLP to fit a target function, printing the decreasing loss.
//!
//! This is the end-to-end milestone: a forward pass traces the autograd graph,
//! backward fills gradients, and SGD moves the parameters. The loss should drop
//! over the epochs.

use rand::SeedableRng;
use rand::rngs::StdRng;

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::nn::{Linear, Module, Sequential, Tanh};
use oxigrad_core::optim::Sgd;
use oxigrad_core::tensor::Tensor;

fn main() {
    // Dataset: fit y = x^2 on points in [-1, 1].
    let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let ys: Vec<f64> = xs.iter().map(|&x| x * x).collect();
    let xs_t = Tensor::<f64, CpuParallel>::new(&xs, &[5, 1], ()).unwrap();
    let ys_t = Tensor::<f64, CpuParallel>::new(&ys, &[5, 1], ()).unwrap();

    let mut rng = StdRng::seed_from_u64(0);
    let mut model = Sequential::<f64, CpuParallel>::new()
        .push(Linear::new(1, 8, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(8, 1, (), &mut rng).unwrap());

    let sgd = Sgd::<f64>::new(0.1);

    for epoch in 0..600 {
        let pred = model.forward(&xs_t).unwrap();
        let loss = pred.mse(&ys_t).unwrap();
        loss.backward().unwrap();

        let mut params = model.parameters_mut();
        sgd.step(&mut params).unwrap();

        if epoch % 100 == 0 || epoch == 599 {
            println!("epoch {epoch:>3}: loss = {:.6}", loss.item().unwrap());
        }
    }
}
