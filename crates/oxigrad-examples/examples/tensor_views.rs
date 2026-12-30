//! Zero-copy view operations: transpose, narrow, squeeze, unsqueeze, reshape.

use oxigrad_core::backend::cpu::CpuParallel;
use oxigrad_core::tensor::Tensor;

fn main() {
    let a = Tensor::<i32, CpuParallel>::new(&[1, 2, 3, 4, 5, 6], &[2, 3], ()).unwrap();

    // Transpose swaps axes without touching the underlying buffer.
    let t = a.transpose(0, 1).unwrap();
    println!("transpose: {}", t);

    // Narrow slices `len` elements starting at `start` along an axis.
    let n = a.narrow(1, 1, 2).unwrap();
    println!("narrow:    {}", n);

    // Reshape.
    let r = a.reshape(&[3, 2]).unwrap();
    println!("reshape:   {}", r);

    // squeeze removes size-1 axes; unsqueeze adds them back.
    let s = Tensor::<i32, CpuParallel>::new(&[1, 2, 3], &[1, 3, 1], ()).unwrap();
    println!("squeeze:   {:?}", s.squeeze().unwrap().shape().dims());
    println!("unsqueeze: {:?}", s.unsqueeze(0).unwrap().shape().dims());
}
