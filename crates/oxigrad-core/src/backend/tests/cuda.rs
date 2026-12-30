//! Tests that compare the [`Cuda`](crate::backend::cuda::Cuda) backend against
//! the CPU reference backend on real hardware.
//!
//! Every test here self-skips when no CUDA device is available, so they stay
//! green on machines and CI runners without an NVIDIA GPU.

use std::sync::Arc;

use cudarc::driver::CudaContext;

use crate::{
    backend::{cpu::CpuParallel, cuda::Cuda},
    tensor::Tensor,
};

/// Returns a CUDA device, or `None` (and a note) when unavailable.
fn cuda_device() -> Option<Arc<CudaContext>> {
    match CudaContext::new(0) {
        Ok(dev) => Some(dev),
        Err(e) => {
            eprintln!("skipping CUDA test: no CUDA device ({e})");
            None
        }
    }
}

fn eq_f32(a: f32, b: f32, tol: f32) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a == b {
        return true; // also covers ±inf == ±inf
    }
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs()).max(1.0);
    diff <= tol * scale
}

fn assert_close_f32(cpu: &[f32], cuda: &[f32], tol: f32) {
    assert_eq!(cpu.len(), cuda.len(), "length mismatch");
    for (&a, &b) in cpu.iter().zip(cuda) {
        assert!(
            eq_f32(a, b, tol),
            "f32 mismatch: cpu={a} cuda={b} (tol={tol})"
        );
    }
}

fn eq_f64(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a == b {
        return true;
    }
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs()).max(1.0);
    diff <= tol * scale
}

fn assert_close_f64(cpu: &[f64], cuda: &[f64], tol: f64) {
    assert_eq!(cpu.len(), cuda.len(), "length mismatch");
    for (&a, &b) in cpu.iter().zip(cuda) {
        assert!(
            eq_f64(a, b, tol),
            "f64 mismatch: cpu={a} cuda={b} (tol={tol})"
        );
    }
}

fn assert_eq_bool(cpu: &[bool], cuda: &[bool]) {
    assert_eq!(cpu.len(), cuda.len(), "length mismatch");
    for (&a, &b) in cpu.iter().zip(cuda) {
        assert_eq!(a, b, "bool mismatch");
    }
}

/// A non-contiguous view (transpose) to exercise the gather path.
#[test]
fn cuda_matches_cpu_f32() {
    let Some(dev) = cuda_device() else { return };
    let tol = 1e-4;

    let a: Vec<f32> = (0..6).map(|i| (i as f32) * 0.7 - 1.0).collect();
    let b: Vec<f32> = (0..6).map(|i| (i as f32) * 0.3 + 0.5).collect();

    let ca = Tensor::<f32, Cuda>::new(&a, &[2, 3], dev.clone()).unwrap();
    let cb = Tensor::<f32, Cuda>::new(&b, &[2, 3], dev.clone()).unwrap();
    let pa = Tensor::<f32, CpuParallel>::new(&a, &[2, 3], ()).unwrap();
    let pb = Tensor::<f32, CpuParallel>::new(&b, &[2, 3], ()).unwrap();

    // binary
    for (name, cpu, cuda) in [
        ("add", pa.add(&pb).unwrap(), ca.add(&cb).unwrap()),
        ("sub", pa.sub(&pb).unwrap(), ca.sub(&cb).unwrap()),
        ("mul", pa.mul(&pb).unwrap(), ca.mul(&cb).unwrap()),
        ("div", pa.div(&pb).unwrap(), ca.div(&cb).unwrap()),
        ("min", pa.min(&pb).unwrap(), ca.min(&cb).unwrap()),
        ("max", pa.max(&pb).unwrap(), ca.max(&cb).unwrap()),
    ] {
        assert_close_f32(&cpu.to_vec(), &cuda.to_vec(), tol);
        let _ = name;
    }

    // unary
    for (name, cpu, cuda) in [
        ("neg", pa.neg().unwrap(), ca.neg().unwrap()),
        ("abs", pa.abs().unwrap(), ca.abs().unwrap()),
        ("signum", pa.signum().unwrap(), ca.signum().unwrap()),
        ("exp", pa.exp().unwrap(), ca.exp().unwrap()),
        ("ln", pa.ln().unwrap(), ca.ln().unwrap()),
        ("sqrt", pa.sqrt().unwrap(), ca.sqrt().unwrap()),
        ("tanh", pa.tanh().unwrap(), ca.tanh().unwrap()),
        ("sigmoid", pa.sigmoid().unwrap(), ca.sigmoid().unwrap()),
        ("relu", pa.relu().unwrap(), ca.relu().unwrap()),
        ("silu", pa.silu().unwrap(), ca.silu().unwrap()),
        ("floor", pa.floor().unwrap(), ca.floor().unwrap()),
        ("ceil", pa.ceil().unwrap(), ca.ceil().unwrap()),
        ("round", pa.round().unwrap(), ca.round().unwrap()),
        ("recip", pa.recip().unwrap(), ca.recip().unwrap()),
        ("rsqrt", pa.rsqrt().unwrap(), ca.rsqrt().unwrap()),
        ("sin", pa.sin().unwrap(), ca.sin().unwrap()),
        ("cos", pa.cos().unwrap(), ca.cos().unwrap()),
        ("log2", pa.log2().unwrap(), ca.log2().unwrap()),
        ("exp2", pa.exp2().unwrap(), ca.exp2().unwrap()),
    ] {
        assert_close_f32(&cpu.to_vec(), &cuda.to_vec(), tol);
        let _ = name;
    }

    // scalar ops
    for (name, cpu, cuda) in [
        (
            "add_scalar",
            pa.add_scalar(2.0).unwrap(),
            ca.add_scalar(2.0).unwrap(),
        ),
        (
            "mul_scalar",
            pa.mul_scalar(3.0).unwrap(),
            ca.mul_scalar(3.0).unwrap(),
        ),
        (
            "clamp",
            pa.clamp(-0.5, 1.5).unwrap(),
            ca.clamp(-0.5, 1.5).unwrap(),
        ),
        ("powi", pa.powi(3).unwrap(), ca.powi(3).unwrap()),
        ("powf", pa.powf(2.0).unwrap(), ca.powf(2.0).unwrap()),
        (
            "leaky_relu",
            pa.leaky_relu(0.1).unwrap(),
            ca.leaky_relu(0.1).unwrap(),
        ),
        ("elu", pa.elu(1.0).unwrap(), ca.elu(1.0).unwrap()),
    ] {
        assert_close_f32(&cpu.to_vec(), &cuda.to_vec(), tol);
        let _ = name;
    }

    // reductions
    let a4: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let p4 = Tensor::<f32, CpuParallel>::new(&a4, &[2, 3, 4], ()).unwrap();
    let c4 = Tensor::<f32, Cuda>::new(&a4, &[2, 3, 4], dev.clone()).unwrap();
    for axes in [
        vec![0],
        vec![1],
        vec![2],
        vec![0, 1],
        vec![1, 2],
        vec![0, 1, 2],
    ] {
        assert_close_f32(
            &p4.sum(&axes).unwrap().to_vec(),
            &c4.sum(&axes).unwrap().to_vec(),
            1e-3,
        );
        assert_close_f32(
            &p4.mean(&axes).unwrap().to_vec(),
            &c4.mean(&axes).unwrap().to_vec(),
            1e-3,
        );
        assert_close_f32(
            &p4.amax(&axes).unwrap().to_vec(),
            &c4.amax(&axes).unwrap().to_vec(),
            1e-3,
        );
    }

    // matmul 2D and batched
    let m1: Vec<f32> = (0..6).map(|i| (i as f32) + 1.0).collect(); // 2x3
    let m2: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5).collect(); // 3x4
    let pm1 = Tensor::<f32, CpuParallel>::new(&m1, &[2, 3], ()).unwrap();
    let pm2 = Tensor::<f32, CpuParallel>::new(&m2, &[3, 4], ()).unwrap();
    let cm1 = Tensor::<f32, Cuda>::new(&m1, &[2, 3], dev.clone()).unwrap();
    let cm2 = Tensor::<f32, Cuda>::new(&m2, &[3, 4], dev.clone()).unwrap();
    assert_close_f32(
        &pm1.matmul(&pm2).unwrap().to_vec(),
        &cm1.matmul(&cm2).unwrap().to_vec(),
        1e-3,
    );

    let b1: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1).collect(); // 2x3x4
    let b2: Vec<f32> = (0..40).map(|i| (i as f32) * 0.05).collect(); // 2x4x5
    let pb1 = Tensor::<f32, CpuParallel>::new(&b1, &[2, 3, 4], ()).unwrap();
    let pb2 = Tensor::<f32, CpuParallel>::new(&b2, &[2, 4, 5], ()).unwrap();
    let cb1 = Tensor::<f32, Cuda>::new(&b1, &[2, 3, 4], dev.clone()).unwrap();
    let cb2 = Tensor::<f32, Cuda>::new(&b2, &[2, 4, 5], dev.clone()).unwrap();
    assert_close_f32(
        &pb1.matmul(&pb2).unwrap().to_vec(),
        &cb1.matmul(&cb2).unwrap().to_vec(),
        1e-3,
    );

    // comparisons
    assert_eq_bool(&pa.eq(&pb).unwrap().to_vec(), &ca.eq(&cb).unwrap().to_vec());
    assert_eq_bool(&pa.lt(&pb).unwrap().to_vec(), &ca.lt(&cb).unwrap().to_vec());
    assert_eq_bool(&pa.ge(&pb).unwrap().to_vec(), &ca.ge(&cb).unwrap().to_vec());
    assert_eq_bool(
        &pa.is_finite().unwrap().to_vec(),
        &ca.is_finite().unwrap().to_vec(),
    );

    // select
    let cond = vec![true, false, true, false, true, false];
    let pc = Tensor::<bool, CpuParallel>::new(&cond, &[2, 3], ()).unwrap();
    let cc = Tensor::<bool, Cuda>::new(&cond, &[2, 3], dev.clone()).unwrap();
    assert_close_f32(
        &pc.select(&pa, &pb).unwrap().to_vec(),
        &cc.select(&ca, &cb).unwrap().to_vec(),
        tol,
    );

    // cast f32 -> f64 -> f32
    let cast_up = ca.cast::<f64>().unwrap();
    let cast_back = cast_up.cast::<f32>().unwrap();
    assert_close_f32(&a, &cast_back.to_vec(), tol);

    // non-contiguous view (transpose) through an op
    let pt = pa.transpose(0, 1).unwrap();
    let ct = ca.transpose(0, 1).unwrap();
    assert_close_f32(
        &pt.add(&pt).unwrap().to_vec(),
        &ct.add(&ct).unwrap().to_vec(),
        tol,
    );
}

#[test]
fn cuda_matches_cpu_f64() {
    let Some(dev) = cuda_device() else { return };
    let tol = 1e-10;

    let a: Vec<f64> = (0..8).map(|i| (i as f64) * 0.37 - 1.2).collect();
    let b: Vec<f64> = (0..8).map(|i| (i as f64) * 0.21 + 0.4).collect();

    let ca = Tensor::<f64, Cuda>::new(&a, &[2, 4], dev.clone()).unwrap();
    let cb = Tensor::<f64, Cuda>::new(&b, &[2, 4], dev.clone()).unwrap();
    let pa = Tensor::<f64, CpuParallel>::new(&a, &[2, 4], ()).unwrap();
    let pb = Tensor::<f64, CpuParallel>::new(&b, &[2, 4], ()).unwrap();

    for (cpu, cuda) in [
        (pa.add(&pb).unwrap(), ca.add(&cb).unwrap()),
        (pa.mul(&pb).unwrap(), ca.mul(&cb).unwrap()),
        (pa.div(&pb).unwrap(), ca.div(&cb).unwrap()),
        (pa.exp().unwrap(), ca.exp().unwrap()),
        (pa.tanh().unwrap(), ca.tanh().unwrap()),
        (pa.sigmoid().unwrap(), ca.sigmoid().unwrap()),
    ] {
        assert_close_f64(&cpu.to_vec(), &cuda.to_vec(), tol);
    }

    // reductions
    let a3: Vec<f64> = (0..24).map(|i| (i as f64) * 0.5 - 5.0).collect();
    let p3 = Tensor::<f64, CpuParallel>::new(&a3, &[2, 3, 4], ()).unwrap();
    let c3 = Tensor::<f64, Cuda>::new(&a3, &[2, 3, 4], dev.clone()).unwrap();
    assert_close_f64(
        &p3.sum(&[1]).unwrap().to_vec(),
        &c3.sum(&[1]).unwrap().to_vec(),
        1e-8,
    );
    assert_close_f64(
        &p3.mean(&[0, 2]).unwrap().to_vec(),
        &c3.mean(&[0, 2]).unwrap().to_vec(),
        1e-8,
    );

    // matmul
    let m1: Vec<f64> = (0..6).map(|i| i as f64 + 1.0).collect(); // 2x3
    let m2: Vec<f64> = (0..12).map(|i| i as f64 * 0.25).collect(); // 3x4
    let pm1 = Tensor::<f64, CpuParallel>::new(&m1, &[2, 3], ()).unwrap();
    let pm2 = Tensor::<f64, CpuParallel>::new(&m2, &[3, 4], ()).unwrap();
    let cm1 = Tensor::<f64, Cuda>::new(&m1, &[2, 3], dev.clone()).unwrap();
    let cm2 = Tensor::<f64, Cuda>::new(&m2, &[3, 4], dev.clone()).unwrap();
    assert_close_f64(
        &pm1.matmul(&pm2).unwrap().to_vec(),
        &cm1.matmul(&cm2).unwrap().to_vec(),
        1e-10,
    );
}

/// End-to-end autograd: a tiny tracked expression, backward, and gradient
/// retrieval on both backends. Exercises `backward`'s `CastOps<bool, T>` and
/// `OrdOps` requirements beyond the raw-op tests above.
#[test]
fn cuda_backward_matches_cpu() {
    let Some(dev) = cuda_device() else { return };
    let data = [0.5f32, -1.2, 2.0, 0.3];

    let px = Tensor::<f32, CpuParallel>::new(&data, &[4], ())
        .unwrap()
        .requires_grad(true);
    let cx = Tensor::<f32, Cuda>::new(&data, &[4], dev.clone())
        .unwrap()
        .requires_grad(true);

    // y = sum(x * x); dy/dx = 2x
    let py = px.mul(&px).unwrap().sum(&[0]).unwrap();
    let cy = cx.mul(&cx).unwrap().sum(&[0]).unwrap();

    assert_close_f32(&py.to_vec(), &cy.to_vec(), 1e-4);

    py.backward().unwrap();
    cy.backward().unwrap();

    let pg = px.grad().unwrap().to_vec();
    let cg = cx.grad().unwrap().to_vec();
    assert_close_f32(&pg, &cg, 1e-4);

    let expected: Vec<f32> = data.iter().map(|x| 2.0 * x).collect();
    assert_close_f32(&expected, &cg, 1e-4);
}
