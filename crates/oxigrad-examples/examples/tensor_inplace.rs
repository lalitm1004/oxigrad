//! In-place operations and the `*Assign` operator traits.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    // In-place methods reuse the tensor's buffer.
    let mut a = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ()).unwrap();
    let b = Tensor::<f32, CpuParallel>::new(&[10.0, 20.0, 30.0], &[3], ()).unwrap();
    a.add_(&b).unwrap();
    println!("after add_: {}", a);

    // The `+=`/`*=` operators are thin wrappers over the in-place methods.
    let mut c = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ()).unwrap();
    c += &b;
    c *= 2.0;
    println!("after +=/*=: {}", c);
}
