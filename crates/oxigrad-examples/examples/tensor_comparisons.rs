//! Comparisons (which write bool tensors) and masked `select`.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    let a = Tensor::<i32, CpuParallel>::new(&[1, 2, 3, 4], &[4], ()).unwrap();
    let b = Tensor::<i32, CpuParallel>::full(2, &[4], ()).unwrap();

    // Comparisons return bool tensors.
    let gt = a.gt(&b).unwrap();
    println!("a > b: {}", gt);

    // `select` picks from `x` where the mask is true, `y` otherwise.
    let x = Tensor::<i32, CpuParallel>::new(&[10, 20, 30, 40], &[4], ()).unwrap();
    let y = Tensor::<i32, CpuParallel>::new(&[0, 0, 0, 0], &[4], ()).unwrap();
    let masked = gt.select(&x, &y).unwrap();
    println!("selected: {}", masked);
}
