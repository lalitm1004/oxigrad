//! A tiny two-layer perceptron forward pass: matmul, ReLU, and sigmoid.
//!
//! Uses the standard "batch of 1" convention: input is `[1, in]` and each
//! weight matrix maps `[in, out]`.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn relu(t: &Tensor<f32, CpuParallel>) -> Tensor<f32, CpuParallel> {
    let zeros = Tensor::<f32, CpuParallel>::full(0.0, t.shape().dims(), ()).unwrap();
    t.max(&zeros).unwrap()
}

fn main() {
    // x: [1, 3] -> h: [1, 4] (ReLU) -> y: [1, 2] (sigmoid).
    let x = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3], ()).unwrap();

    let w1 = Tensor::<f32, CpuParallel>::new(
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        &[3, 4],
        (),
    )
    .unwrap();
    let b1 = Tensor::<f32, CpuParallel>::full(0.1, &[4], ()).unwrap();

    let w2 =
        Tensor::<f32, CpuParallel>::new(&[0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5], &[4, 2], ())
            .unwrap();
    let b2 = Tensor::<f32, CpuParallel>::full(0.0, &[2], ()).unwrap();

    // h = relu(x @ w1 + b1)
    let h = &x.matmul(&w1).unwrap() + &b1;
    let h = relu(&h);

    // y = sigmoid(h @ w2 + b2)
    let y = &h.matmul(&w2).unwrap() + &b2;
    let y = y.sigmoid().unwrap();

    println!("output: {}", y);
}
