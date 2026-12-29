//! Reverse-mode autograd: mark leaves with `requires_grad(true)`, run a
//! forward pass, then backprop. No `Graph` is named at the call site: each
//! leaf gets its own graph lazily, and combining tensors merges their graphs.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    // Tracked leaves: these get gradients. Note the independent graphs: `x`
    // and `w` each created their own graph, merged on the first op.
    let x = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    let w = Tensor::<f32, CpuParallel>::new(&[4.0, 5.0, 6.0], &[3], ())
        .unwrap()
        .requires_grad(true);

    // Forward: y = x * w, then loss = sum(y).
    let y = x.mul(&w).unwrap();
    let loss = y.sum(&[0]).unwrap();

    println!("x      = {}", x);
    println!("w      = {}", w);
    println!("loss   = {}", loss);
    println!("x.is_tracked() = {}", x.is_tracked());

    // Backprop.
    loss.backward().unwrap();

    println!("dL/dx  = {}", x.grad().unwrap()); // should equal w
    println!("dL/dw  = {}", w.grad().unwrap()); // should equal x

    // A one-layer "network": y = relu(x @ w + b), loss = sum(y).
    // Weights chosen so the ReLU is active for both hidden units.
    let x2 = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 0.5], &[1, 3], ())
        .unwrap()
        .requires_grad(true);
    let w1 = Tensor::new(&[0.5, 0.3, 0.8, 0.1, 0.4, 0.2], &[3, 2], ()).unwrap();
    let b1 = Tensor::new(&[0.1, 0.1], &[2], ()).unwrap();
    let zeros = Tensor::new(&[0.0, 0.0], &[2], ()).unwrap();

    let h = x2
        .matmul(&w1)
        .unwrap()
        .add(&b1)
        .unwrap()
        .max(&zeros)
        .unwrap(); // relu
    let loss2 = h.sum(&[0, 1]).unwrap();
    loss2.backward().unwrap();
    println!("\nloss2   = {}", loss2);
    println!("dL2/dx2 = {}", x2.grad().unwrap());
}
