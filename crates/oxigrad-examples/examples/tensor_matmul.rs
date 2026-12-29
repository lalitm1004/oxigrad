//! Matrix multiplication, including a batched case.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    // 2x3 @ 3x2 = 2x2.
    let a = Tensor::<f32, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ()).unwrap();
    let b =
        Tensor::<f32, CpuParallel>::new(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2], ()).unwrap();
    println!("matmul: {}", a.matmul(&b).unwrap());

    // Batched: [2, 2, 3] @ [2, 3, 2] = [2, 2, 2].
    let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
    let a = Tensor::<f32, CpuParallel>::new(&data, &[2, 2, 3], ()).unwrap();
    let b = Tensor::<f32, CpuParallel>::full(1.0, &[2, 3, 2], ()).unwrap();
    println!("batched: {}", a.matmul(&b).unwrap());
}
