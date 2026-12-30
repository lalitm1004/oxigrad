//! Reductions: sum, mean, and prod along axes.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    let a = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ()).unwrap();

    println!("sum over axis 1:   {}", a.sum(&[1]).unwrap());
    println!("sum over all axes: {}", a.sum(&[0, 1]).unwrap());
    println!("mean over axis 0:  {}", a.mean(&[0]).unwrap());
    println!("mean over all axes:  {}", a.mean(&[0, 1]).unwrap());
    println!("prod over axis 1:  {}", a.prod(&[1]).unwrap());
}
