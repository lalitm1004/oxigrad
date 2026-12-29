//! Arithmetic with broadcasting, scalar ops, and the operator traits.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    let a = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ()).unwrap();
    let b = Tensor::<f32, CpuParallel>::new(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3], ())
        .unwrap();

    // Broadcasting: [3] + [2, 3] -> [2, 3].
    let c = &a + &b;
    println!("broadcast add: {}", c);

    // Scalar multiplication, via operator and via method.
    println!("scalar mul: {}", (&a * 2.0));
    println!("scalar sub: {}", a.sub_scalar(1.0).unwrap());

    // Elementwise with an explicitly shaped operand.
    let two = Tensor::<f32, CpuParallel>::full(2.0, &[3], ()).unwrap();
    println!("mul: {}", a.mul(&two).unwrap());
    println!("div: {}", (&a / &two));
}
