//! Basic construction, accessors, and scalar extraction.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    // Build a 2x3 tensor from a slice of data.
    let t = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ()).unwrap();
    println!("shape: {:?}", t.shape().dims());
    println!("rank: {}, size: {}", t.rank(), t.size());
    println!("data:  {}", t);

    // A scalar tensor (shape []) and `item()`.
    let scalar = Tensor::<f32, CpuParallel>::new(&[42.0], &[], ()).unwrap();
    println!("scalar: {}", scalar.item().unwrap());

    // A filled tensor.
    let zeros = Tensor::<f32, CpuParallel>::full(0.0, &[2, 2], ()).unwrap();
    println!("zeros: {}", zeros);
}
