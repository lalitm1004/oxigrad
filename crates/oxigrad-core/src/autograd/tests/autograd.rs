//! Tests for reverse-mode autograd, using finite-difference gradient checks.

use crate::autograd::Graph;
use crate::backend::cpu::CpuParallel;
use crate::tensor::Tensor;

/// Central-difference gradient of `f` with respect to `x`.
fn numerical_grad(
    f: impl Fn(Tensor<f64, CpuParallel>) -> f64,
    x_data: &[f64],
    dims: &[usize],
) -> Tensor<f64, CpuParallel> {
    let eps = 1e-6;
    let mut grads = vec![0.0; x_data.len()];
    for i in 0..x_data.len() {
        let mut xp = x_data.to_vec();
        xp[i] += eps;
        let mut xm = x_data.to_vec();
        xm[i] -= eps;
        let fp = f(Tensor::new(&xp, dims, ()).unwrap());
        let fm = f(Tensor::new(&xm, dims, ()).unwrap());
        grads[i] = (fp - fm) / (2.0 * eps);
    }
    Tensor::new(&grads, dims, ()).unwrap()
}

fn assert_close(a: &Tensor<f64, CpuParallel>, b: &Tensor<f64, CpuParallel>, tol: f64) {
    let av = a.to_vec();
    let bv = b.to_vec();
    assert_eq!(av.len(), bv.len());
    for (x, y) in av.iter().zip(&bv) {
        assert!((x - y).abs() < tol, "{x} != {y}");
    }
}

/// Checks the gradient of a unary `op` against central differences.
fn check_unary(op: impl Fn(&Tensor<f64, CpuParallel>) -> Tensor<f64, CpuParallel>, x_data: &[f64]) {
    let x = Tensor::<f64, CpuParallel>::new(x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    let loss = op(&x).sum(&[0]).unwrap();
    loss.backward().unwrap();
    let f = |t: Tensor<f64, CpuParallel>| op(&t).sum(&[0]).unwrap().item().unwrap();
    assert_close(&x.grad().unwrap(), &numerical_grad(f, x_data, &[3]), 1e-5);
}

#[test]
fn mul_backward() {
    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&[1.0, 2.0, 3.0], &[3], ()).unwrap();
    let w = g.leaf(&[0.5, -1.0, 2.0], &[3], ()).unwrap();
    let loss = x.mul(&w).unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.5, -1.0, 2.0]);
    assert_eq!(w.grad().unwrap().to_vec(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn mean_backward() {
    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2], ()).unwrap();
    let loss = x.mean(&[0, 1]).unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.25; 4]);
}

#[test]
fn broadcast_backward() {
    let g = Graph::<f64, CpuParallel>::new();
    let x = g
        .leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ())
        .unwrap();
    let b = g.leaf(&[10.0, 20.0, 30.0], &[3], ()).unwrap();
    let loss = x.add(&b).unwrap().sum(&[0, 1]).unwrap();
    loss.backward().unwrap();
    // d/db of the sum is the batch size along the broadcast axis.
    assert_eq!(b.grad().unwrap().to_vec(), vec![2.0, 2.0, 2.0]);
}

#[test]
fn relu_backward() {
    let x_data = [-1.0, 0.0, 2.0, 3.0];
    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&x_data, &[4], ()).unwrap();
    let zeros = Tensor::new(&[0.0; 4], &[4], ()).unwrap();
    let loss = x.max(&zeros).unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn sigmoid_backward_numerical() {
    let x_data = [0.5, -1.0, 2.0];
    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&x_data, &[3], ()).unwrap();
    let loss = x.sigmoid().unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();

    let f = |x: Tensor<f64, CpuParallel>| x.sigmoid().unwrap().sum(&[0]).unwrap().item().unwrap();
    assert_close(&x.grad().unwrap(), &numerical_grad(f, &x_data, &[3]), 1e-6);
}

#[test]
fn matmul_backward_numerical() {
    let x_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = Tensor::new(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.5], &[3, 2], ()).unwrap();

    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&x_data, &[2, 3], ()).unwrap();
    let loss = x.matmul(&w).unwrap().sum(&[0, 1]).unwrap();
    loss.backward().unwrap();

    let f =
        |x: Tensor<f64, CpuParallel>| x.matmul(&w).unwrap().sum(&[0, 1]).unwrap().item().unwrap();
    assert_close(
        &x.grad().unwrap(),
        &numerical_grad(f, &x_data, &[2, 3]),
        1e-6,
    );
}

#[test]
fn mlp_backward_numerical() {
    // y = sigmoid(relu(x @ w1 + b1) @ w2 + b2), loss = sum(y)
    let x_data = [1.0, -2.0, 0.5];
    let w1 = Tensor::new(&[0.5, -0.3, 0.8, 0.1, 0.4, -0.2], &[3, 2], ()).unwrap();
    let b1 = Tensor::new(&[0.1, -0.1], &[2], ()).unwrap();
    let w2 = Tensor::new(&[0.7, -0.6], &[2, 1], ()).unwrap();
    let b2 = Tensor::new(&[0.2], &[1], ()).unwrap();

    let forward = |x: Tensor<f64, CpuParallel>| -> f64 {
        let zeros = Tensor::new(&[0.0, 0.0], &[2], ()).unwrap();
        let h = x.matmul(&w1).unwrap().add(&b1).unwrap();
        let h = h.max(&zeros).unwrap();
        let y = h.matmul(&w2).unwrap().add(&b2).unwrap();
        y.sigmoid().unwrap().sum(&[0, 1]).unwrap().item().unwrap()
    };

    let g = Graph::<f64, CpuParallel>::new();
    let x = g.leaf(&x_data, &[1, 3], ()).unwrap();
    let zeros = Tensor::new(&[0.0, 0.0], &[2], ()).unwrap();
    let h = x.matmul(&w1).unwrap().add(&b1).unwrap();
    let h = h.max(&zeros).unwrap();
    let y = h.matmul(&w2).unwrap().add(&b2).unwrap();
    let loss = y.sigmoid().unwrap().sum(&[0, 1]).unwrap();
    loss.backward().unwrap();

    assert_close(
        &x.grad().unwrap(),
        &numerical_grad(forward, &x_data, &[1, 3]),
        1e-5,
    );
}

#[test]
fn requires_grad_builder() {
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    assert!(x.is_tracked());

    let loss = x.sigmoid().unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();

    // d sigmoid(x) / dx = sigmoid(x) * (1 - sigmoid(x))
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let expected: Vec<f64> = [1.0, 2.0, 3.0]
        .iter()
        .map(|&v| sig(v) * (1.0 - sig(v)))
        .collect();
    let grad = x.grad().unwrap().to_vec();
    for (a, b) in grad.iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

#[test]
fn requires_grad_detach() {
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0], &[2], ())
        .unwrap()
        .requires_grad(true);
    let x = x.requires_grad(false);
    assert!(!x.is_tracked());
    assert!(x.backward().is_err());
}

#[test]
fn independent_graphs_compose() {
    // Two leaves created independently (each in its own graph) must merge so
    // gradients reach BOTH.
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    let w = Tensor::<f64, CpuParallel>::new(&[0.5, -1.0, 2.0], &[3], ())
        .unwrap()
        .requires_grad(true);

    let loss = x.mul(&w).unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();

    assert_eq!(x.grad().unwrap().to_vec(), vec![0.5, -1.0, 2.0]);
    assert_eq!(w.grad().unwrap().to_vec(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn independent_graphs_compose_uneven() {
    // `w` has a pre-existing chain (its graph is larger), so the merge must
    // relocate `x`'s fresh leaf into `w`'s graph and still flow gradients
    // through the chain.
    let w = Tensor::<f64, CpuParallel>::new(&[0.5, -1.0, 2.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    let w_processed = w.sigmoid().unwrap();
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);

    let loss = x.mul(&w_processed).unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();

    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    // dL/dw = x * sigmoid'(w); dL/dx = sigmoid(w)
    let expected_w: Vec<f64> = [0.5, -1.0, 2.0]
        .iter()
        .zip([1.0, 2.0, 3.0])
        .map(|(&wv, xv)| xv * sig(wv) * (1.0 - sig(wv)))
        .collect();
    let expected_x: Vec<f64> = [0.5, -1.0, 2.0].iter().map(|&wv| sig(wv)).collect();

    for (a, b) in w.grad().unwrap().to_vec().iter().zip(expected_w) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
    for (a, b) in x.grad().unwrap().to_vec().iter().zip(expected_x) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

#[test]
fn transpose_before_matmul_tracked() {
    // A tracked tensor flowing through a transpose must keep its gradient.
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ())
        .unwrap()
        .requires_grad(true);
    let w = Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2], ()).unwrap(); // untracked

    let y = x.transpose(0, 1).unwrap().matmul(&w).unwrap();
    let loss = y.sum(&[0, 1]).unwrap();
    loss.backward().unwrap();

    // dL/dx = transpose(dL/dx_t). dL/dx_t[i,j] = sum of w[j,:] = [3, 7].
    assert_eq!(
        x.grad().unwrap().to_vec(),
        vec![3.0, 3.0, 3.0, 7.0, 7.0, 7.0]
    );
}

#[test]
fn reshape_backward_numerical() {
    let x_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[2, 3], ())
        .unwrap()
        .requires_grad(true);

    // loss = sum(r * r) over r = reshape(x); d loss / dx = 2x.
    let r = x.reshape(&[3, 2]).unwrap();
    let loss = r.mul(&r).unwrap().sum(&[0, 1]).unwrap();
    loss.backward().unwrap();

    let expected: Vec<f64> = x_data.iter().map(|&v| 2.0 * v).collect();
    assert_eq!(x.grad().unwrap().to_vec(), expected);
}

#[test]
fn squeeze_unsqueeze_backward() {
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[1, 3, 1], ())
        .unwrap()
        .requires_grad(true);

    let s = x.squeeze().unwrap(); // [3]
    let u = s.unsqueeze(0).unwrap(); // [1, 3]
    let loss = u.sum(&[0, 1]).unwrap();
    loss.backward().unwrap();

    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0, 1.0, 1.0]);
}

#[test]
fn unary_ops_backward_numerical() {
    let positive = [0.5, 1.5, 2.0];
    check_unary(|t| t.ln().unwrap(), &positive);
    check_unary(|t| t.tanh().unwrap(), &positive);
    check_unary(|t| t.sqrt().unwrap(), &positive);
    check_unary(|t| t.rsqrt().unwrap(), &positive);
    check_unary(|t| t.recip().unwrap(), &positive);

    let mixed = [0.5, -1.5, 2.0];
    check_unary(|t| t.abs().unwrap(), &mixed);
    check_unary(|t| t.relu().unwrap(), &mixed);
}

#[test]
fn unary_math_ops_backward_numerical() {
    let positive = [0.3, 0.8, 1.2];
    check_unary(|t| t.sin().unwrap(), &positive);
    check_unary(|t| t.cos().unwrap(), &positive);
    check_unary(|t| t.tan().unwrap(), &positive);
    check_unary(|t| t.sinh().unwrap(), &positive);
    check_unary(|t| t.cosh().unwrap(), &positive);
    check_unary(|t| t.log2().unwrap(), &positive);
    check_unary(|t| t.log10().unwrap(), &positive);
    check_unary(|t| t.exp2().unwrap(), &positive);
    check_unary(|t| t.ln_1p().unwrap(), &positive);
    check_unary(|t| t.exp_m1().unwrap(), &positive);
}

#[test]
fn relu_backward_exact() {
    let x = Tensor::<f64, CpuParallel>::new(&[-1.0, 0.0, 2.0, 3.0], &[4], ())
        .unwrap()
        .requires_grad(true);
    let loss = x.relu().unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn softmax_forward_stable() {
    // Large values must not overflow; softmax of equal logits is uniform.
    let x = Tensor::<f64, CpuParallel>::new(&[1000.0, 1000.0, 1000.0], &[3], ())
        .unwrap()
        .softmax(0)
        .unwrap();
    let v = x.to_vec();
    for &e in &v {
        assert!((e - 1.0 / 3.0).abs() < 1e-9);
    }
}

#[test]
fn softmax_backward_numerical() {
    let x_data = [1.0, 2.0, 3.0];
    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    let w = Tensor::<f64, CpuParallel>::new(&[0.5, 1.5, 2.5], &[3], ()).unwrap();

    let loss = x.softmax(0).unwrap().mul(&w).unwrap().sum(&[0]).unwrap();
    loss.backward().unwrap();

    let f = |t: Tensor<f64, CpuParallel>| {
        t.softmax(0)
            .unwrap()
            .mul(&w)
            .unwrap()
            .sum(&[0])
            .unwrap()
            .item()
            .unwrap()
    };
    assert_close(&x.grad().unwrap(), &numerical_grad(f, &x_data, &[3]), 1e-5);
}

#[test]
fn log_softmax_backward_numerical() {
    let x_data = [1.0, 2.0, 3.0];
    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    let w = Tensor::<f64, CpuParallel>::new(&[0.5, -1.0, 2.0], &[3], ()).unwrap();

    let loss = x
        .log_softmax(0)
        .unwrap()
        .mul(&w)
        .unwrap()
        .sum(&[0])
        .unwrap();
    loss.backward().unwrap();

    let f = |t: Tensor<f64, CpuParallel>| {
        t.log_softmax(0)
            .unwrap()
            .mul(&w)
            .unwrap()
            .sum(&[0])
            .unwrap()
            .item()
            .unwrap()
    };
    assert_close(&x.grad().unwrap(), &numerical_grad(f, &x_data, &[3]), 1e-5);
}

#[test]
fn mse_backward_exact() {
    let pred = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    let target = Tensor::<f64, CpuParallel>::new(&[4.0, 5.0, 6.0], &[3], ()).unwrap();

    let loss = pred.mse(&target).unwrap();
    loss.backward().unwrap();

    // grad = 2(pred - target)/n = 2 * (-3) / 3 = -2
    assert_eq!(pred.grad().unwrap().to_vec(), vec![-2.0, -2.0, -2.0]);
}

#[test]
fn cross_entropy_backward_exact() {
    let logits = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], ())
        .unwrap()
        .requires_grad(true);
    let target =
        Tensor::<f64, CpuParallel>::new(&[0.0, 1.0, 0.0, 1.0, 0.0, 0.0], &[2, 3], ()).unwrap();

    let loss = logits.cross_entropy(&target).unwrap();
    loss.backward().unwrap();

    // grad = (softmax(logits) - target) / batch
    let sm = |x: &[f64]| {
        let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = x.iter().map(|&v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|&v| v / s).collect::<Vec<f64>>()
    };
    let s0 = sm(&[1.0, 2.0, 3.0]);
    let s1 = sm(&[4.0, 5.0, 6.0]);
    let expected = [
        (s0[0]) / 2.0,
        (s0[1] - 1.0) / 2.0,
        (s0[2]) / 2.0,
        (s1[0] - 1.0) / 2.0,
        (s1[1]) / 2.0,
        (s1[2]) / 2.0,
    ];

    let grad = logits.grad().unwrap().to_vec();
    for (a, b) in grad.iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

#[test]
fn scalar_ops_backward() {
    let x_data = [1.0, 2.0, 3.0];
    let s = 4.0;

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.mul_scalar(s)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![s; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.div_scalar(s)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0 / s; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.add_scalar(s)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.sub_scalar(s)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0; 3]);
}

#[test]
fn zero_grad_ops_backward() {
    let x_data = [1.5, -1.5, 2.5];

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.floor().unwrap().sum(&[0]).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.ceil().unwrap().sum(&[0]).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.round().unwrap().sum(&[0]).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 3]);

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.signum().unwrap().sum(&[0]).unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 3]);
}

#[test]
fn pow_backward() {
    let x_data = [1.0, 2.0, 3.0];

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.powi(2).unwrap().sum(&[0]).unwrap().backward().unwrap();
    let expected: Vec<f64> = x_data.iter().map(|&v| 2.0 * v).collect();
    for (a, b) in x.grad().unwrap().to_vec().iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.powi(3).unwrap().sum(&[0]).unwrap().backward().unwrap();
    let expected: Vec<f64> = x_data.iter().map(|&v| 3.0 * v * v).collect();
    for (a, b) in x.grad().unwrap().to_vec().iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[3], ())
        .unwrap()
        .requires_grad(true);
    x.powf(1.5).unwrap().sum(&[0]).unwrap().backward().unwrap();
    let expected: Vec<f64> = x_data.iter().map(|&v| 1.5 * v.sqrt()).collect();
    for (a, b) in x.grad().unwrap().to_vec().iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

#[test]
fn prod_backward() {
    let x = Tensor::<f64, CpuParallel>::new(&[2.0, 3.0, 4.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    x.prod(&[0]).unwrap().backward().unwrap();
    // prod = 24; grad_i = prod / x_i
    assert_eq!(x.grad().unwrap().to_vec(), vec![12.0, 8.0, 6.0]);
}

#[test]
fn clamp_backward() {
    let x = Tensor::<f64, CpuParallel>::new(&[-1.0, 0.5, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    x.clamp(0.0, 2.0)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0, 1.0, 0.0]);
}

#[test]
fn select_backward() {
    let cond = Tensor::<bool, CpuParallel>::new(&[true, false, true], &[3], ()).unwrap();
    let a = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    let b = Tensor::<f64, CpuParallel>::new(&[10.0, 20.0, 30.0], &[3], ())
        .unwrap()
        .requires_grad(true);

    cond.select(&a, &b)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(a.grad().unwrap().to_vec(), vec![1.0, 0.0, 1.0]);
    assert_eq!(b.grad().unwrap().to_vec(), vec![0.0, 1.0, 0.0]);
}

#[test]
fn no_grad_prevents_recording() {
    let x = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);

    let y = crate::autograd::no_grad(|| x.mul_scalar(2.0).unwrap());
    assert!(!y.is_tracked());
    assert!(x.is_tracked());
}

#[test]
fn silu_backward_numerical() {
    let mixed = [0.5, -1.5, 2.0];
    check_unary(|t| t.silu().unwrap(), &mixed);
}

#[test]
fn leaky_relu_backward() {
    let alpha = 0.01;
    let x = Tensor::<f64, CpuParallel>::new(&[-1.0, 0.5, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    x.leaky_relu(alpha)
        .unwrap()
        .sum(&[0])
        .unwrap()
        .backward()
        .unwrap();
    let expected = Tensor::<f64, CpuParallel>::new(&[alpha, 1.0, 1.0], &[3], ()).unwrap();
    assert_close(&x.grad().unwrap(), &expected, 1e-9);
}

#[test]
fn elu_backward() {
    let alpha = 1.0;
    let x = Tensor::<f64, CpuParallel>::new(&[-1.0, 0.5, 3.0], &[3], ())
        .unwrap()
        .requires_grad(true);
    x.elu(alpha).unwrap().sum(&[0]).unwrap().backward().unwrap();
    // grad = alpha * exp(x) where x < 0, else 1
    let expected =
        Tensor::<f64, CpuParallel>::new(&[alpha * (-1.0f64).exp(), 1.0, 1.0], &[3], ()).unwrap();
    assert_close(&x.grad().unwrap(), &expected, 1e-9);
}

#[test]
fn permute_backward() {
    let x_data: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[2, 3, 4], ())
        .unwrap()
        .requires_grad(true);
    x.permute(&[1, 2, 0])
        .unwrap()
        .sum(&[0, 1, 2])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0; 24]);
}

#[test]
fn flatten_backward() {
    let x_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::<f64, CpuParallel>::new(&x_data, &[2, 3], ())
        .unwrap()
        .requires_grad(true);
    let y = x.flatten().unwrap();
    (&y * &y).sum(&[0]).unwrap().backward().unwrap();
    let expected: Vec<f64> = x_data.iter().map(|&v| 2.0 * v).collect();
    let expected = Tensor::<f64, CpuParallel>::new(&expected, &[2, 3], ()).unwrap();
    assert_close(&x.grad().unwrap(), &expected, 1e-9);
}

#[test]
fn concat_forward_and_backward() {
    // 1-D forward
    let a = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0], &[2], ()).unwrap();
    let b = Tensor::<f64, CpuParallel>::new(&[3.0, 4.0, 5.0], &[3], ()).unwrap();
    let c = a.concat(&b, 0).unwrap();
    assert_eq!(c.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(c.shape().dims(), vec![5]);

    // 2-D backward along axis 1
    let a = Tensor::<f64, CpuParallel>::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2], ())
        .unwrap()
        .requires_grad(true);
    let b = Tensor::<f64, CpuParallel>::new(&[5.0, 6.0], &[2, 1], ())
        .unwrap()
        .requires_grad(true);
    a.concat(&b, 1)
        .unwrap()
        .sum(&[0, 1])
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(a.grad().unwrap().to_vec(), vec![1.0; 4]);
    assert_eq!(b.grad().unwrap().to_vec(), vec![1.0; 2]);
}
