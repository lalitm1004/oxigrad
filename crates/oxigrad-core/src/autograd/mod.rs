//! Reverse-mode automatic differentiation.
//!
//! A [`Graph`] records the forward computation as a DAG of operation nodes.
//! Ops on tracked tensors append a node (materializing untracked inputs as
//! constant leaves); [`Tensor::backward`](crate::tensor::Tensor::backward) then
//! walks the graph in reverse, accumulating gradients into each leaf.
//!
//! Recording is disabled during the backward pass so gradient computations do
//! not re-record into the graph.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use crate::backend::{Backend, CastOps, FloatOps, OrdOps};
use crate::dtype::traits::{Element, Float};
use crate::tensor::{Tensor, TensorResult};

/// A node id in the computation graph.
pub type NodeId = usize;

thread_local! {
    /// Whether forward ops should record into the graph. Disabled during the
    /// backward pass.
    static RECORD: Cell<bool> = const { Cell::new(true) };
}

/// Sets the recording flag and restores it on drop.
pub(crate) struct RecordGuard(bool);

impl RecordGuard {
    pub(crate) fn disabled() -> Self {
        RECORD.with(|r| {
            let prev = r.get();
            r.set(false);
            RecordGuard(prev)
        })
    }
}

impl Drop for RecordGuard {
    fn drop(&mut self) {
        RECORD.with(|r| r.set(self.0));
    }
}

/// Whether forward ops should currently record.
pub(crate) fn recording() -> bool {
    RECORD.with(|r| r.get())
}

/// Runs `f` with recording disabled, so tensor operations inside do not trace
/// into any computation graph.
///
/// This is inference mode: useful for evaluating a model (for example rendering
/// a decision boundary) without growing its computation graph.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    let _guard = RecordGuard::disabled();
    f()
}

/// The operation a node computes. Inputs and extra metadata live separately in
/// [`Node`], so `remap` and the optimizer can treat inputs uniformly.
#[derive(Clone)]
pub(crate) enum OpKind {
    Leaf,
    Add,
    Sub,
    Mul,
    Div,
    AddScalar,
    SubScalar,
    MulScalar,
    DivScalar,
    Neg,
    Max,
    Min,
    Exp,
    Sigmoid,
    Log,
    Tanh,
    Sqrt,
    Rsqrt,
    Abs,
    Recip,
    Relu,
    Silu,
    LeakyRelu,
    Elu,
    Floor,
    Ceil,
    Round,
    Signum,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Log2,
    Log10,
    Exp2,
    Ln1p,
    Expm1,
    Pow,
    Prod,
    Clamp,
    Select,
    Softmax,
    LogSoftmax,
    Mse,
    CrossEntropy,
    Sum,
    Mean,
    Matmul,
    Transpose,
    Reshape,
    Squeeze,
    Unsqueeze,
    Permute,
    Concat,
}

/// Extra metadata for parameterized ops, carrying the scalar `T` values an op
/// needs (for example a scale factor or a clamp bound).
#[derive(Clone)]
pub(crate) enum OpParams<T: Element> {
    None,
    Axes(Vec<usize>),
    Transpose(usize, usize),
    Axis(usize),
    Scalar(T),
    Scalar2(T, T),
    Permute(Vec<usize>),
}

/// Stable identity of one graph node, shared by the tensor and its arena slot.
///
/// The fields are interior-mutable so [`Graph::merge`] can relocate a node in
/// place without invalidating any tensor that holds this handle.
pub(crate) struct NodeRef<T: Element, B: Backend<T>> {
    graph: RefCell<Graph<T, B>>,
    id: Cell<NodeId>,
}

impl<T: Element, B: Backend<T>> NodeRef<T, B> {
    /// The graph this node currently lives in.
    pub(crate) fn graph(&self) -> Graph<T, B> {
        self.graph.borrow().clone()
    }

    /// The node id within its graph.
    pub(crate) fn id(&self) -> NodeId {
        self.id.get()
    }
}

/// A node: the op kind, inputs, metadata, output value, gradient, and handle.
struct Node<T: Element, B: Backend<T>> {
    kind: OpKind,
    params: OpParams<T>,
    inputs: Vec<NodeId>,
    value: Tensor<T, B>,
    grad: Option<Tensor<T, B>>,
    track: Weak<NodeRef<T, B>>,
}

/// The shared, mutable graph data.
struct GraphData<T: Element, B: Backend<T>> {
    nodes: Vec<Node<T, B>>,
}

/// A computation graph. Cloning is cheap (shared interior).
pub struct Graph<T: Element, B: Backend<T>> {
    data: Rc<RefCell<GraphData<T, B>>>,
}

impl<T: Element, B: Backend<T>> Clone for Graph<T, B> {
    fn clone(&self) -> Self {
        Self {
            data: Rc::clone(&self.data),
        }
    }
}

impl<T: Element, B: Backend<T>> Graph<T, B> {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self {
            data: Rc::new(RefCell::new(GraphData { nodes: Vec::new() })),
        }
    }

    /// Creates a leaf tensor that requires grad, tracked by this graph.
    pub fn leaf(
        &self,
        data: &[T],
        dims: &[usize],
        device: B::Device,
    ) -> TensorResult<Tensor<T, B>> {
        let tensor = Tensor::new(data, dims, device)?;
        let (_, track) = self.push(OpKind::Leaf, OpParams::None, Vec::new(), tensor.clone());
        Ok(tensor.tracked(track))
    }

    /// Records an op, returning the tagged result tensor.
    pub(crate) fn record(
        &self,
        kind: OpKind,
        params: OpParams<T>,
        inputs: Vec<NodeId>,
        value: Tensor<T, B>,
    ) -> Tensor<T, B> {
        let (_, track) = self.push(kind, params, inputs, value.clone());
        value.tracked(track)
    }

    /// Tags an existing tensor as a fresh leaf, returning the tracked tensor.
    pub(crate) fn track_leaf(&self, tensor: Tensor<T, B>) -> Tensor<T, B> {
        let (_, track) = self.push(OpKind::Leaf, OpParams::None, Vec::new(), tensor.clone());
        tensor.tracked(track)
    }

    fn push(
        &self,
        kind: OpKind,
        params: OpParams<T>,
        inputs: Vec<NodeId>,
        value: Tensor<T, B>,
    ) -> (NodeId, Rc<NodeRef<T, B>>) {
        let mut data = self.data.borrow_mut();
        let id = data.nodes.len();
        let track = Rc::new(NodeRef {
            graph: RefCell::new(Graph::clone(self)),
            id: Cell::new(id),
        });
        data.nodes.push(Node {
            kind,
            params,
            inputs,
            value,
            grad: None,
            // `track` is held weakly here: the `NodeRef` is kept alive by the
            // tensors that reference it, while the graph owns the nodes. A strong
            // back-reference would form a cycle (graph -> node -> ref -> graph)
            // that `Rc` never collects, leaking every recorded tensor.
            track: Rc::downgrade(&track),
        });
        (id, track)
    }

    /// Whether `self` and `other` share the same underlying graph data.
    pub(crate) fn same(&self, other: &Graph<T, B>) -> bool {
        Rc::ptr_eq(&self.data, &other.data)
    }

    /// The number of nodes in the graph.
    pub(crate) fn len(&self) -> usize {
        self.data.borrow().nodes.len()
    }

    /// Merges `other` into `self`, relocating every node of `other` and
    /// rewriting its handle so tensors that referenced `other` keep pointing at
    /// the right node. `other` is left empty.
    pub(crate) fn merge(&self, other: &Graph<T, B>) {
        if Rc::ptr_eq(&self.data, &other.data) {
            return;
        }
        let mut moved = std::mem::take(&mut other.data.borrow_mut().nodes);
        let mut target = self.data.borrow_mut();
        let offset = target.nodes.len();
        for (i, mut node) in moved.drain(..).enumerate() {
            remap(&mut node.inputs, offset);
            if let Some(track) = node.track.upgrade() {
                track.id.set(offset + i);
                track.graph.replace(Graph::clone(self));
            }
            target.nodes.push(node);
        }
    }
}

impl<T: Element, B: Backend<T>> Default for Graph<T, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>> Graph<T, B> {
    /// Runs reverse-mode backward from `root`, filling each leaf's gradient.
    pub(crate) fn backward(&self, root: NodeId) {
        let _guard = RecordGuard::disabled();
        let mut data = self.data.borrow_mut();

        let shape = data.nodes[root].value.shape().dims().to_vec();
        let device = data.nodes[root].value.device().clone();
        data.nodes[root].grad = Some(Tensor::full(T::ONE, &shape, device).unwrap());

        for id in (0..=root).rev() {
            let Some(g) = data.nodes[id].grad.clone() else {
                continue;
            };
            let kind = data.nodes[id].kind.clone();
            let params = data.nodes[id].params.clone();
            let inputs = data.nodes[id].inputs.clone();
            let value = data.nodes[id].value.clone();
            backward_op(&mut data, kind, params, inputs, value, g);
        }
    }

    /// Returns the gradient of `node`, if it has been computed.
    pub(crate) fn grad(&self, node: NodeId) -> Option<Tensor<T, B>> {
        self.data.borrow().nodes[node].grad.clone()
    }
}

/// Accumulates `grad` into `node`'s gradient, summing it down to the node's
/// shape (to reverse any broadcasting).
fn accumulate<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>>(
    data: &mut GraphData<T, B>,
    node: NodeId,
    grad: Tensor<T, B>,
) {
    let target = data.nodes[node].value.shape().dims().to_vec();
    let grad = sum_to(&grad, &target);
    match &mut data.nodes[node].grad {
        Some(existing) => *existing = existing.add(&grad).unwrap(),
        None => data.nodes[node].grad = Some(grad),
    }
}

/// Applies one op's backward step, propagating `g` (the output gradient) to the
/// op's inputs.
fn backward_op<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>>(
    data: &mut GraphData<T, B>,
    kind: OpKind,
    params: OpParams<T>,
    inputs: Vec<NodeId>,
    value: Tensor<T, B>,
    g: Tensor<T, B>,
) {
    match kind {
        OpKind::Leaf => {}
        OpKind::Add => {
            accumulate(data, inputs[0], g.clone());
            accumulate(data, inputs[1], g);
        }
        OpKind::Sub => {
            accumulate(data, inputs[0], g.clone());
            accumulate(data, inputs[1], -g);
        }
        OpKind::Mul => {
            let va = data.nodes[inputs[0]].value.clone();
            let vb = data.nodes[inputs[1]].value.clone();
            accumulate(data, inputs[0], &g * &vb);
            accumulate(data, inputs[1], &g * &va);
        }
        OpKind::Div => {
            let va = data.nodes[inputs[0]].value.clone();
            let vb = data.nodes[inputs[1]].value.clone();
            accumulate(data, inputs[0], &g / &vb);
            accumulate(data, inputs[1], -(&g * &va) / (&vb * &vb));
        }
        OpKind::AddScalar | OpKind::SubScalar => accumulate(data, inputs[0], g),
        OpKind::MulScalar => {
            let OpParams::Scalar(s) = params else {
                unreachable!("MulScalar requires Scalar params");
            };
            accumulate(data, inputs[0], g.mul_scalar(s).unwrap());
        }
        OpKind::DivScalar => {
            let OpParams::Scalar(s) = params else {
                unreachable!("DivScalar requires Scalar params");
            };
            accumulate(data, inputs[0], g.div_scalar(s).unwrap());
        }
        OpKind::Floor | OpKind::Ceil | OpKind::Round | OpKind::Signum => {
            let zero = Tensor::full(T::ZERO, g.shape().dims(), g.device().clone()).unwrap();
            accumulate(data, inputs[0], zero);
        }
        OpKind::Sin => {
            let x = data.nodes[inputs[0]].value.clone();
            let cos_x = x.cos().unwrap();
            accumulate(data, inputs[0], &g * &cos_x);
        }
        OpKind::Cos => {
            let x = data.nodes[inputs[0]].value.clone();
            let neg_sin = x.sin().unwrap().neg().unwrap();
            accumulate(data, inputs[0], &g * &neg_sin);
        }
        OpKind::Tan => {
            let one_plus = value.mul(&value).unwrap().add_scalar(T::ONE).unwrap();
            accumulate(data, inputs[0], &g * &one_plus);
        }
        OpKind::Sinh => {
            let x = data.nodes[inputs[0]].value.clone();
            let cosh_x = x.cosh().unwrap();
            accumulate(data, inputs[0], &g * &cosh_x);
        }
        OpKind::Cosh => {
            let x = data.nodes[inputs[0]].value.clone();
            let sinh_x = x.sinh().unwrap();
            accumulate(data, inputs[0], &g * &sinh_x);
        }
        OpKind::Log2 => {
            let x = data.nodes[inputs[0]].value.clone();
            let ln2 = T::from_usize(2).ln();
            accumulate(data, inputs[0], (&g / &x).div_scalar(ln2).unwrap());
        }
        OpKind::Log10 => {
            let x = data.nodes[inputs[0]].value.clone();
            let ln10 = T::from_usize(10).ln();
            accumulate(data, inputs[0], (&g / &x).div_scalar(ln10).unwrap());
        }
        OpKind::Exp2 => {
            let ln2 = T::from_usize(2).ln();
            accumulate(data, inputs[0], (&g * &value).mul_scalar(ln2).unwrap());
        }
        OpKind::Ln1p => {
            let x = data.nodes[inputs[0]].value.clone();
            let one_plus = x.add_scalar(T::ONE).unwrap();
            accumulate(data, inputs[0], &g / &one_plus);
        }
        OpKind::Expm1 => {
            let e = value.add_scalar(T::ONE).unwrap();
            accumulate(data, inputs[0], &g * &e);
        }
        OpKind::Pow => {
            let OpParams::Scalar(n) = params else {
                unreachable!("Pow requires Scalar params");
            };
            let x = data.nodes[inputs[0]].value.clone();
            let x_pow = x.powf(n - T::ONE).unwrap();
            accumulate(data, inputs[0], (&g * &x_pow).mul_scalar(n).unwrap());
        }
        OpKind::Prod => {
            let OpParams::Axes(axes) = params else {
                unreachable!("Prod requires Axes params");
            };
            let x = data.nodes[inputs[0]].value.clone();
            let dims = x.shape().dims().to_vec();
            let prod = expand(&value, &axes, &dims);
            let g_expanded = expand(&g, &axes, &dims);
            let g_prod = &g_expanded * &prod;
            accumulate(data, inputs[0], &g_prod / &x);
        }
        OpKind::Clamp => {
            let OpParams::Scalar2(lo, hi) = params else {
                unreachable!("Clamp requires Scalar2 params");
            };
            let x = data.nodes[inputs[0]].value.clone();
            let dims = x.shape().dims();
            let device = x.device().clone();
            let lo_t = Tensor::full(lo, dims, device.clone()).unwrap();
            let hi_t = Tensor::full(hi, dims, device).unwrap();
            let above = x.gt(&lo_t).unwrap().cast::<T>().unwrap();
            let below = x.lt(&hi_t).unwrap().cast::<T>().unwrap();
            let mask = &above * &below;
            accumulate(data, inputs[0], &g * &mask);
        }
        OpKind::Select => {
            let mask = data.nodes[inputs[2]].value.clone();
            accumulate(data, inputs[0], &g * &mask);
            let one_minus = mask.neg().unwrap().add_scalar(T::ONE).unwrap();
            accumulate(data, inputs[1], &g * &one_minus);
        }
        OpKind::Neg => accumulate(data, inputs[0], -g),
        OpKind::Max => {
            let va = data.nodes[inputs[0]].value.clone();
            let vb = data.nodes[inputs[1]].value.clone();
            let ga = &g * &va.gt(&vb).unwrap().cast::<T>().unwrap();
            let gb = &g * &va.le(&vb).unwrap().cast::<T>().unwrap();
            accumulate(data, inputs[0], ga);
            accumulate(data, inputs[1], gb);
        }
        OpKind::Min => {
            let va = data.nodes[inputs[0]].value.clone();
            let vb = data.nodes[inputs[1]].value.clone();
            let ga = &g * &va.lt(&vb).unwrap().cast::<T>().unwrap();
            let gb = &g * &va.ge(&vb).unwrap().cast::<T>().unwrap();
            accumulate(data, inputs[0], ga);
            accumulate(data, inputs[1], gb);
        }
        OpKind::Exp => accumulate(data, inputs[0], &g * &value),
        OpKind::Sigmoid => {
            let one_minus = value.neg().unwrap().add_scalar(T::ONE).unwrap();
            let grad = &(&g * &value) * &one_minus;
            accumulate(data, inputs[0], grad);
        }
        OpKind::Log => {
            let x = data.nodes[inputs[0]].value.clone();
            accumulate(data, inputs[0], &g / &x);
        }
        OpKind::Tanh => {
            let y2 = value.mul(&value).unwrap();
            let one_minus_y2 = y2.neg().unwrap().add_scalar(T::ONE).unwrap();
            accumulate(data, inputs[0], &g * &one_minus_y2);
        }
        OpKind::Sqrt => {
            let two_value = value.mul_scalar(T::from_usize(2)).unwrap();
            accumulate(data, inputs[0], &g / &two_value);
        }
        OpKind::Rsqrt => {
            let y3 = value.mul(&value).unwrap().mul(&value).unwrap();
            let dy = y3.div_scalar(T::from_usize(2)).unwrap().neg().unwrap();
            accumulate(data, inputs[0], &g * &dy);
        }
        OpKind::Abs => {
            let x = data.nodes[inputs[0]].value.clone();
            let sign = x.signum().unwrap();
            accumulate(data, inputs[0], &g * &sign);
        }
        OpKind::Recip => {
            let y2 = value.mul(&value).unwrap().neg().unwrap();
            accumulate(data, inputs[0], &g * &y2);
        }
        OpKind::Relu => {
            let x = data.nodes[inputs[0]].value.clone();
            let zeros = Tensor::full(T::ZERO, x.shape().dims(), x.device().clone()).unwrap();
            let mask = x.gt(&zeros).unwrap().cast::<T>().unwrap();
            accumulate(data, inputs[0], &g * &mask);
        }
        OpKind::Silu => {
            let x = data.nodes[inputs[0]].value.clone();
            let sig = x.sigmoid().unwrap();
            let one_minus_sig = sig.neg().unwrap().add_scalar(T::ONE).unwrap();
            let one_plus = x.mul(&one_minus_sig).unwrap().add_scalar(T::ONE).unwrap();
            let grad_per = sig.mul(&one_plus).unwrap();
            accumulate(data, inputs[0], &g * &grad_per);
        }
        OpKind::LeakyRelu => {
            let OpParams::Scalar(alpha) = params else {
                unreachable!("LeakyRelu requires Scalar params");
            };
            let x = data.nodes[inputs[0]].value.clone();
            let zeros = Tensor::full(T::ZERO, x.shape().dims(), x.device().clone()).unwrap();
            let mask = x.gt(&zeros).unwrap().cast::<T>().unwrap();
            let one_minus_mask = mask.neg().unwrap().add_scalar(T::ONE).unwrap();
            let slope = mask
                .add(&one_minus_mask.mul_scalar(alpha).unwrap())
                .unwrap();
            accumulate(data, inputs[0], &g * &slope);
        }
        OpKind::Elu => {
            let OpParams::Scalar(alpha) = params else {
                unreachable!("Elu requires Scalar params");
            };
            let x = data.nodes[inputs[0]].value.clone();
            let zeros = Tensor::full(T::ZERO, x.shape().dims(), x.device().clone()).unwrap();
            let mask = x.gt(&zeros).unwrap().cast::<T>().unwrap();
            let one_minus_mask = mask.neg().unwrap().add_scalar(T::ONE).unwrap();
            let value_plus_alpha = value.add_scalar(alpha).unwrap();
            let grad_per = mask
                .add(&one_minus_mask.mul(&value_plus_alpha).unwrap())
                .unwrap();
            accumulate(data, inputs[0], &g * &grad_per);
        }
        OpKind::Softmax => {
            let OpParams::Axis(axis) = params else {
                unreachable!("Softmax requires Axis params");
            };
            // grad = softmax * (g - sum(g * softmax, axis)), softmax = value.
            let gsm = g.mul(&value).unwrap();
            let sg = gsm
                .sum(&[axis])
                .unwrap()
                .unsqueeze(axis)
                .unwrap()
                .broadcast_to(value.shape().dims())
                .unwrap();
            let grad = value.mul(&g.sub(&sg).unwrap()).unwrap();
            accumulate(data, inputs[0], grad);
        }
        OpKind::LogSoftmax => {
            let OpParams::Axis(axis) = params else {
                unreachable!("LogSoftmax requires Axis params");
            };
            // grad = g - softmax(x) * sum(g, axis), softmax = exp(value).
            let sm = value.exp().unwrap();
            let sg = g
                .sum(&[axis])
                .unwrap()
                .unsqueeze(axis)
                .unwrap()
                .broadcast_to(value.shape().dims())
                .unwrap();
            let grad = g.sub(&sm.mul(&sg).unwrap()).unwrap();
            accumulate(data, inputs[0], grad);
        }
        OpKind::Mse => {
            let pred = data.nodes[inputs[0]].value.clone();
            let target = data.nodes[inputs[1]].value.clone();
            let n = pred.shape().size().max(1);
            let scale = T::from_usize(2) / T::from_usize(n);
            let diff = pred.sub(&target).unwrap();
            let gp = g.mul(&diff).unwrap().mul_scalar(scale).unwrap();
            accumulate(data, inputs[0], gp.clone());
            accumulate(data, inputs[1], -gp);
        }
        OpKind::CrossEntropy => {
            let logits = data.nodes[inputs[0]].value.clone();
            let target = data.nodes[inputs[1]].value.clone();
            let dims = logits.shape().dims().to_vec();
            let axis = dims.len() - 1;
            let classes = dims[axis].max(1);
            let batch = logits.shape().size() / classes;
            let lsm = logits.log_softmax(axis).unwrap();
            let sm = lsm.exp().unwrap();
            let scale = T::ONE / T::from_usize(batch.max(1));
            let gl = g
                .mul(&sm.sub(&target).unwrap())
                .unwrap()
                .mul_scalar(scale)
                .unwrap();
            accumulate(data, inputs[0], gl);
            let gt = g
                .mul(&lsm.neg().unwrap())
                .unwrap()
                .mul_scalar(scale)
                .unwrap();
            accumulate(data, inputs[1], gt);
        }
        OpKind::Sum => {
            let OpParams::Axes(axes) = params else {
                unreachable!("Sum requires Axes params");
            };
            let dims = data.nodes[inputs[0]].value.shape().dims().to_vec();
            let grad = expand(&g, &axes, &dims);
            accumulate(data, inputs[0], grad);
        }
        OpKind::Mean => {
            let OpParams::Axes(axes) = params else {
                unreachable!("Mean requires Axes params");
            };
            let dims = data.nodes[inputs[0]].value.shape().dims().to_vec();
            let n: usize = axes.iter().map(|&ax| dims[ax]).product();
            let g = g.div_scalar(T::from_usize(n.max(1))).unwrap();
            let grad = expand(&g, &axes, &dims);
            accumulate(data, inputs[0], grad);
        }
        OpKind::Matmul => {
            let va = data.nodes[inputs[0]].value.clone();
            let vb = data.nodes[inputs[1]].value.clone();
            let rank = va.rank();
            let ga = g
                .matmul(&vb.transpose(rank - 2, rank - 1).unwrap())
                .unwrap();
            let gb = va
                .transpose(rank - 2, rank - 1)
                .unwrap()
                .matmul(&g)
                .unwrap();
            accumulate(data, inputs[0], ga);
            accumulate(data, inputs[1], gb);
        }
        OpKind::Transpose => {
            let OpParams::Transpose(a, b) = params else {
                unreachable!("Transpose requires Transpose params");
            };
            accumulate(data, inputs[0], g.transpose(a, b).unwrap());
        }
        OpKind::Permute => {
            let OpParams::Permute(axes) = params else {
                unreachable!("Permute requires Permute params");
            };
            let mut inv = vec![0usize; axes.len()];
            for (i, &ax) in axes.iter().enumerate() {
                inv[ax] = i;
            }
            accumulate(data, inputs[0], g.permute(&inv).unwrap());
        }
        OpKind::Concat => {
            let OpParams::Axis(axis) = params else {
                unreachable!("Concat requires Axis params");
            };
            let a_len = data.nodes[inputs[0]].value.shape().dims()[axis];
            let b_len = data.nodes[inputs[1]].value.shape().dims()[axis];
            accumulate(data, inputs[0], g.narrow(axis, 0, a_len).unwrap());
            accumulate(data, inputs[1], g.narrow(axis, a_len, b_len).unwrap());
        }
        OpKind::Reshape | OpKind::Squeeze | OpKind::Unsqueeze => {
            let target = data.nodes[inputs[0]].value.shape().dims().to_vec();
            accumulate(data, inputs[0], g.reshape(&target).unwrap());
        }
    }
}

/// Sums `g` down to `target` shape, reversing any broadcasting.
fn sum_to<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>>(
    g: &Tensor<T, B>,
    target: &[usize],
) -> Tensor<T, B> {
    let g_dims = g.shape().dims().to_vec();
    let rank = g_dims.len();
    let pad = rank - target.len();
    let mut t = vec![1usize; pad];
    t.extend_from_slice(target);

    let mut result = g.clone();
    for i in 0..rank {
        if t[i] == 1 && g_dims[i] > 1 {
            result = result.sum(&[i]).unwrap().unsqueeze(i).unwrap();
        }
    }
    result.reshape(target).unwrap()
}

/// Expands `g` (whose shape is the reduction output) back to `target` shape by
/// re-inserting the reduced axes and broadcasting them.
fn expand<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>>(
    g: &Tensor<T, B>,
    axes: &[usize],
    target: &[usize],
) -> Tensor<T, B> {
    let mut result = g.clone();
    let mut axes: Vec<usize> = axes.to_vec();
    axes.sort_unstable();
    for ax in axes {
        result = result.unsqueeze(ax).unwrap();
    }
    result.broadcast_to(target).unwrap()
}

/// Adds `offset` to every node id referenced by a node, used when relocating a
/// node between graphs.
fn remap(inputs: &mut [NodeId], offset: NodeId) {
    for id in inputs {
        *id += offset;
    }
}

#[cfg(test)]
mod tests;
