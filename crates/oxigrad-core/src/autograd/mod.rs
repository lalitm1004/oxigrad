//! Reverse-mode automatic differentiation.
//!
//! A [`Graph`] records the forward computation as a DAG of `Op` nodes. Ops on
//! tracked tensors append a node (materializing untracked inputs as constant
//! leaves); [`Tensor::backward`](crate::tensor::Tensor::backward) then walks
//! the graph in reverse, accumulating gradients into each leaf.
//!
//! Recording is disabled during the backward pass so gradient computations do
//! not re-record into the graph.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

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

/// A forward operation, parameterized by the ids of its inputs.
#[derive(Clone)]
pub(crate) enum Op {
    Leaf,
    Add { a: NodeId, b: NodeId },
    Sub { a: NodeId, b: NodeId },
    Mul { a: NodeId, b: NodeId },
    Div { a: NodeId, b: NodeId },
    Neg { a: NodeId },
    Max { a: NodeId, b: NodeId },
    Min { a: NodeId, b: NodeId },
    Exp { a: NodeId },
    Sigmoid { a: NodeId },
    Sum { a: NodeId, axes: Vec<usize> },
    Mean { a: NodeId, axes: Vec<usize> },
    Matmul { a: NodeId, b: NodeId },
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

/// A node: the op, the output value, the accumulated gradient, and its handle.
struct Node<T: Element, B: Backend<T>> {
    op: Op,
    value: Tensor<T, B>,
    grad: Option<Tensor<T, B>>,
    track: Rc<NodeRef<T, B>>,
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
        let (_, track) = self.push(Op::Leaf, tensor.clone());
        Ok(tensor.tracked(track))
    }

    /// Records an op, returning the tagged result tensor.
    pub(crate) fn record(&self, op: Op, value: Tensor<T, B>) -> Tensor<T, B> {
        let (_, track) = self.push(op, value.clone());
        value.tracked(track)
    }

    /// Tags an existing tensor as a fresh leaf, returning the tracked tensor.
    pub(crate) fn track_leaf(&self, tensor: Tensor<T, B>) -> Tensor<T, B> {
        let (_, track) = self.push(Op::Leaf, tensor.clone());
        tensor.tracked(track)
    }

    fn push(&self, op: Op, value: Tensor<T, B>) -> (NodeId, Rc<NodeRef<T, B>>) {
        let mut data = self.data.borrow_mut();
        let id = data.nodes.len();
        let track = Rc::new(NodeRef {
            graph: RefCell::new(Graph::clone(self)),
            id: Cell::new(id),
        });
        data.nodes.push(Node {
            op,
            value,
            grad: None,
            track: track.clone(),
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
            remap(&mut node.op, offset);
            node.track.id.set(offset + i);
            node.track.graph.replace(Graph::clone(self));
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
            let op = data.nodes[id].op.clone();
            let value = data.nodes[id].value.clone();
            backward_op(&mut data, op, value, g);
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
    op: Op,
    value: Tensor<T, B>,
    g: Tensor<T, B>,
) {
    match op {
        Op::Leaf => {}
        Op::Add { a, b } => {
            accumulate(data, a, g.clone());
            accumulate(data, b, g);
        }
        Op::Sub { a, b } => {
            accumulate(data, a, g.clone());
            accumulate(data, b, -g);
        }
        Op::Mul { a, b } => {
            let va = data.nodes[a].value.clone();
            let vb = data.nodes[b].value.clone();
            accumulate(data, a, &g * &vb);
            accumulate(data, b, &g * &va);
        }
        Op::Div { a, b } => {
            let va = data.nodes[a].value.clone();
            let vb = data.nodes[b].value.clone();
            accumulate(data, a, &g / &vb);
            accumulate(data, b, -(&g * &va) / (&vb * &vb));
        }
        Op::Neg { a } => accumulate(data, a, -g),
        Op::Max { a, b } => {
            let va = data.nodes[a].value.clone();
            let vb = data.nodes[b].value.clone();
            let ga = &g * &va.gt(&vb).unwrap().cast::<T>().unwrap();
            let gb = &g * &va.le(&vb).unwrap().cast::<T>().unwrap();
            accumulate(data, a, ga);
            accumulate(data, b, gb);
        }
        Op::Min { a, b } => {
            let va = data.nodes[a].value.clone();
            let vb = data.nodes[b].value.clone();
            let ga = &g * &va.lt(&vb).unwrap().cast::<T>().unwrap();
            let gb = &g * &va.ge(&vb).unwrap().cast::<T>().unwrap();
            accumulate(data, a, ga);
            accumulate(data, b, gb);
        }
        Op::Exp { a } => accumulate(data, a, &g * &value),
        Op::Sigmoid { a } => {
            let one_minus = value.neg().unwrap().add_scalar(T::ONE).unwrap();
            let grad = &(&g * &value) * &one_minus;
            accumulate(data, a, grad);
        }
        Op::Sum { a, axes } => {
            let dims = data.nodes[a].value.shape().dims().to_vec();
            let grad = expand(&g, &axes, &dims);
            accumulate(data, a, grad);
        }
        Op::Mean { a, axes } => {
            let dims = data.nodes[a].value.shape().dims().to_vec();
            let n: usize = axes.iter().map(|&ax| dims[ax]).product();
            let g = g.div_scalar(T::from_usize(n.max(1))).unwrap();
            let grad = expand(&g, &axes, &dims);
            accumulate(data, a, grad);
        }
        Op::Matmul { a, b } => {
            let va = data.nodes[a].value.clone();
            let vb = data.nodes[b].value.clone();
            let rank = va.rank();
            let ga = g
                .matmul(&vb.transpose(rank - 2, rank - 1).unwrap())
                .unwrap();
            let gb = va
                .transpose(rank - 2, rank - 1)
                .unwrap()
                .matmul(&g)
                .unwrap();
            accumulate(data, a, ga);
            accumulate(data, b, gb);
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

/// Adds `offset` to every node id referenced by `op`, used when relocating a
/// node between graphs.
fn remap(op: &mut Op, offset: NodeId) {
    let bump = |id: &mut NodeId| *id += offset;
    match op {
        Op::Leaf => {}
        Op::Add { a, b }
        | Op::Sub { a, b }
        | Op::Mul { a, b }
        | Op::Div { a, b }
        | Op::Max { a, b }
        | Op::Min { a, b }
        | Op::Matmul { a, b } => {
            bump(a);
            bump(b);
        }
        Op::Neg { a }
        | Op::Exp { a }
        | Op::Sigmoid { a }
        | Op::Sum { a, .. }
        | Op::Mean { a, .. } => {
            bump(a);
        }
    }
}

#[cfg(test)]
mod tests;
