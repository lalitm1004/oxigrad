//! The [`Tensor`] type: a view over a backend buffer plus a [`Layout`].
//!
//! A tensor pairs a [`Shape`]/[`Layout`] with a shared, reference-counted
//! backend buffer. Cloning a tensor is therefore cheap: it only bumps an
//! `Arc`, and any number of views can share the same underlying storage.
//!
//! Operations come in three flavors:
//!
//! - **Out-of-place methods** (`.add(...)`, `.sqrt()`, ...) return a fresh
//!   tensor and a [`TensorResult`], since they can fail (device mismatch,
//!   incompatible broadcast).
//! - **In-place methods** (`.add_(...)`, `.mul_scalar_(...)`) mutate `self`
//!   and reuse its buffer where possible.
//! - **Operator traits** (`+`, `*`, `+=`, ...) are thin conveniences that
//!   panic on failure, since a std operator cannot return a `Result`.

use std::fmt;
use std::ops::{
    Add, AddAssign, BitAnd, BitOr, BitXor, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign,
    Shl, Shr, Sub, SubAssign,
};
use std::rc::Rc;
use std::sync::Arc;

use crate::{
    autograd::{Graph, NodeId, NodeRef, OpKind, OpParams, RecordGuard, recording},
    backend::{
        Backend, CastOps, EqOps, FloatOps, FloatPredicateOps, IntegerOps, NumericOps, OrdOps,
        SelectOps, SignedOps,
    },
    dtype::traits::{Element, Float, Integer, Numeric, Signed},
    layout::{Layout, Shape},
};

pub mod error;
pub use error::{TensorError, TensorResult};

/// A view over a shared backend buffer, optionally tracked by an autograd
/// [`Graph`].
pub struct Tensor<T: Element, B: Backend<T>> {
    storage: Arc<B::Storage>,
    layout: Layout,
    device: B::Device,
    node: Option<Rc<NodeRef<T, B>>>,
}

impl<T: Element, B: Backend<T>> Clone for Tensor<T, B> {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            layout: self.layout.clone(),
            device: self.device.clone(),
            node: self.node.clone(),
        }
    }
}

impl<T: Element, B: Backend<T>> Tensor<T, B> {
    /// Constructs an untracked tensor from its parts.
    fn from_parts(storage: Arc<B::Storage>, layout: Layout, device: B::Device) -> Self {
        Self {
            storage,
            layout,
            device,
            node: None,
        }
    }

    /// Tags this tensor as a tracked node in `graph`.
    pub(crate) fn tracked(self, track: Rc<NodeRef<T, B>>) -> Self {
        Self {
            storage: self.storage,
            layout: self.layout,
            device: self.device,
            node: Some(track),
        }
    }

    /// Enables or disables gradient tracking.
    ///
    /// Enabling tags this tensor as a fresh leaf in a new autograd [`Graph`].
    /// The graph is created lazily, so no `Graph` needs to be named at the call
    /// site; combining tensors from different graphs merges their graphs.
    pub fn requires_grad(mut self, on: bool) -> Self {
        if on && self.node.is_none() {
            let graph = Graph::new();
            self = graph.track_leaf(self);
        } else if !on {
            self.node = None;
        }
        self
    }

    /// Whether this tensor is tracked by an autograd graph.
    pub fn is_tracked(&self) -> bool {
        self.node.is_some()
    }

    /// Returns an untracked clone: same data, no autograd node. Used by
    /// optimizers to move a parameter to its updated value without carrying the
    /// old computation graph forward.
    pub fn detach(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            layout: self.layout.clone(),
            device: self.device.clone(),
            node: None,
        }
    }
}

impl<T: Float, B: FloatOps<T> + OrdOps<T> + CastOps<bool, T>> Tensor<T, B> {
    /// Runs reverse-mode backpropagation from this tensor.
    pub fn backward(&self) -> TensorResult<()> {
        let Some(node) = &self.node else {
            return Err(TensorError::NotTracked);
        };
        let graph = node.graph();
        let id = node.id();
        graph.backward(id);
        Ok(())
    }

    /// The gradient of this tensor, if it has been computed.
    pub fn grad(&self) -> Option<Tensor<T, B>> {
        let node = self.node.as_ref()?;
        let graph = node.graph();
        let id = node.id();
        graph.grad(id)
    }
}

impl<T: Element, B: Backend<T>> fmt::Display for Tensor<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.to_vec();
        f.write_str("Tensor(")?;
        fmt_nested(f, &data, self.layout.shape().dims())?;
        write!(f, ", dtype={})", T::DTYPE.name())
    }
}

impl<T: Element, B: Backend<T>> fmt::Debug for Tensor<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Recursively writes `data` (row-major) as a nested `[ ... ]` literal matching
/// `dims`, using `Debug` for the elements so floats keep their `.0` and `NaN`.
fn fmt_nested<T: fmt::Debug>(
    f: &mut fmt::Formatter<'_>,
    data: &[T],
    dims: &[usize],
) -> fmt::Result {
    if dims.is_empty() {
        return write!(f, "{:?}", data[0]);
    }
    let inner: usize = dims[1..].iter().product();
    f.write_str("[")?;
    for i in 0..dims[0] {
        if i > 0 {
            f.write_str(", ")?;
        }
        fmt_nested(f, &data[i * inner..(i + 1) * inner], &dims[1..])?;
    }
    f.write_str("]")
}

impl<T: Element, B: Backend<T>> Tensor<T, B> {
    /// Creates a tensor from a slice of `data` and a shape, on `device`.
    pub fn new(data: &[T], dims: &[usize], device: B::Device) -> TensorResult<Self> {
        let shape = Shape::new(dims)?;
        if data.len() != shape.size() {
            return Err(TensorError::DataSizeMismatch {
                expected: shape.size(),
                actual: data.len(),
            });
        }
        let layout = Layout::contiguous(shape)?;
        Ok(Self::from_parts(
            Arc::new(B::from_slice(data, &device)),
            layout,
            device,
        ))
    }

    /// Creates a tensor filled with `value`, of shape `dims`, on `device`.
    pub fn full(value: T, dims: &[usize], device: B::Device) -> TensorResult<Self> {
        let shape = Shape::new(dims.to_vec())?;
        let layout = Layout::contiguous(shape.clone())?;
        Ok(Self::from_parts(
            Arc::new(B::full(value, shape.size(), &device)),
            layout,
            device,
        ))
    }

    /// The logical shape.
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// The number of axes.
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// The total number of logical elements.
    pub fn size(&self) -> usize {
        self.layout.size()
    }

    /// The device this tensor lives on.
    pub fn device(&self) -> &B::Device {
        &self.device
    }

    /// The layout (shape, strides, offset) describing this view.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Copies this tensor's elements back to the host in row-major order.
    pub fn to_vec(&self) -> Vec<T> {
        if self.layout.is_contiguous() {
            B::to_vec(&self.storage)
        } else {
            B::to_vec(&B::compact(&self.storage, &self.layout))
        }
    }

    /// Returns the single element of a scalar tensor.
    pub fn item(&self) -> TensorResult<T> {
        if self.layout.size() != 1 {
            return Err(TensorError::NotScalar {
                size: self.layout.size(),
            });
        }
        Ok(self.to_vec()[0])
    }

    /// Swaps two axes (a transpose). Pure view, no data movement.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self, TensorError> {
        let result = Self::from_parts(
            Arc::clone(&self.storage),
            self.layout.transpose(a, b)?,
            self.device.clone(),
        );
        Ok(self.record(OpKind::Transpose, OpParams::Transpose(a, b), &[], result))
    }

    /// Reorders axes by the permutation `axes`. Pure view, no data movement.
    pub fn permute(&self, axes: &[usize]) -> Result<Self, TensorError> {
        let result = Self::from_parts(
            Arc::clone(&self.storage),
            self.layout.permute(axes)?,
            self.device.clone(),
        );
        Ok(self.record(
            OpKind::Permute,
            OpParams::Permute(axes.to_vec()),
            &[],
            result,
        ))
    }

    /// Flattens to a 1-D tensor. Equivalent to `reshape(&[size])`.
    pub fn flatten(&self) -> Result<Self, TensorError> {
        self.reshape(&[self.shape().size()])
    }

    /// Concatenates `self` and `other` along `axis`. All other axes must
    /// match. This is a copy, not a view.
    pub fn concat(&self, other: &Self, axis: usize) -> Result<Self, TensorError> {
        self.check_same_device(other)?;
        let ad = self.layout.shape().dims();
        let bd = other.layout.shape().dims();
        let rank = ad.len();
        if rank != bd.len() || axis >= rank {
            return Err(TensorError::ConcatShape {
                a: ad.to_vec(),
                b: bd.to_vec(),
                axis,
            });
        }
        for i in 0..rank {
            if i != axis && ad[i] != bd[i] {
                return Err(TensorError::ConcatShape {
                    a: ad.to_vec(),
                    b: bd.to_vec(),
                    axis,
                });
            }
        }

        let a_vec = self.to_vec();
        let b_vec = other.to_vec();

        let mut out_dims = ad.to_vec();
        out_dims[axis] = ad[axis] + bd[axis];
        let inner: usize = out_dims[axis + 1..].iter().product();
        let a_axis = ad[axis];
        let out_axis = out_dims[axis];
        let out_size: usize = out_dims.iter().product();

        let mut out = Vec::with_capacity(out_size);
        for idx in 0..out_size {
            let inner_idx = idx % inner;
            let axis_idx = (idx / inner) % out_axis;
            let outer_idx = idx / (inner * out_axis);
            let (src, src_axis_size, src_axis_idx) = if axis_idx < a_axis {
                (&a_vec, a_axis, axis_idx)
            } else {
                (&b_vec, bd[axis], axis_idx - a_axis)
            };
            let src_idx = outer_idx * (src_axis_size * inner) + src_axis_idx * inner + inner_idx;
            out.push(src[src_idx]);
        }

        let out_layout = Layout::contiguous(Shape::new(out_dims)?)?;
        let result = Self::from_parts(
            Arc::new(B::from_slice(&out, &self.device)),
            out_layout,
            self.device.clone(),
        );
        Ok(self.record(OpKind::Concat, OpParams::Axis(axis), &[other], result))
    }

    /// Slices `len` elements along `axis`, starting at `start`. Pure view.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self, TensorError> {
        Ok(Self::from_parts(
            Arc::clone(&self.storage),
            self.layout.narrow(axis, start, len)?,
            self.device.clone(),
        ))
    }

    /// Removes every size-1 axis. Pure view.
    pub fn squeeze(&self) -> Result<Self, TensorError> {
        let result = Self::from_parts(
            Arc::clone(&self.storage),
            self.layout.squeeze()?,
            self.device.clone(),
        );
        Ok(self.record(OpKind::Squeeze, OpParams::None, &[], result))
    }

    /// Inserts a size-1 axis at `axis`. Pure view.
    pub fn unsqueeze(&self, axis: usize) -> Result<Self, TensorError> {
        let result = Self::from_parts(
            Arc::clone(&self.storage),
            self.layout.unsqueeze(axis)?,
            self.device.clone(),
        );
        Ok(self.record(OpKind::Unsqueeze, OpParams::None, &[], result))
    }

    /// Reshapes to `dims`. If the current layout is not contiguous, this
    /// compacts first — the one place a "view" op can silently cost a copy.
    pub fn reshape(&self, dims: &[usize]) -> Result<Self, TensorError> {
        let result = match self.layout.reshape(dims.to_vec()) {
            Ok(layout) => Self::from_parts(Arc::clone(&self.storage), layout, self.device.clone()),
            Err(crate::layout::LayoutError::NotContiguous) => {
                let compacted = B::compact(&self.storage, &self.layout);
                let new_layout = Layout::contiguous(Shape::new(dims.to_vec())?)?;
                Self::from_parts(Arc::new(compacted), new_layout, self.device.clone())
            }
            Err(e) => return Err(e.into()),
        };
        Ok(self.record(OpKind::Reshape, OpParams::None, &[], result))
    }

    /// Casts every element from `T` to `U`, producing a `Tensor<U, B>`.
    pub fn cast<U: Element>(&self) -> TensorResult<Tensor<U, B>>
    where
        B: CastOps<T, U> + Backend<U>,
    {
        let storage = B::cast(&self.storage, &self.layout);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Tensor::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    fn check_same_device(&self, other: &Self) -> Result<(), TensorError> {
        if self.device != other.device {
            return Err(TensorError::DeviceMismatch {
                a: format!("{:?}", self.device),
                b: format!("{:?}", other.device),
            });
        }
        Ok(())
    }

    /// Cross-element-type device check (devices are shared across `T`, so the
    /// two `Device` types coincide).
    fn check_same_device_as<U: Element>(&self, other: &Tensor<U, B>) -> Result<(), TensorError>
    where
        B: Backend<U>,
    {
        if self.device != other.device {
            return Err(TensorError::DeviceMismatch {
                a: format!("{:?}", self.device),
                b: format!("{:?}", other.device),
            });
        }
        Ok(())
    }

    /// Broadcasts this tensor to `dims`. Pure view.
    pub fn broadcast_to(&self, dims: &[usize]) -> TensorResult<Self> {
        let layout = self.layout.broadcast_to(dims)?;
        Ok(Self::from_parts(
            Arc::clone(&self.storage),
            layout,
            self.device.clone(),
        ))
    }

    /// Returns the graph node id for this tensor, materializing it as a
    /// constant leaf in `graph` if it is not already tracked.
    fn ensure_node(&self, graph: &Graph<T, B>) -> NodeId {
        match &self.node {
            Some(n) => n.id(),
            None => graph
                .record(OpKind::Leaf, OpParams::None, Vec::new(), self.clone())
                .node
                .unwrap()
                .id(),
        }
    }

    /// Records an op over `self` and `extra` inputs, tagging `result` if any
    /// input is tracked. The graphs of tracked inputs are merged into the
    /// largest before recording; untracked inputs are materialized as leaves.
    fn record(&self, kind: OpKind, params: OpParams<T>, extra: &[&Self], result: Self) -> Self {
        if !recording() {
            return result;
        }
        let mut graph: Option<Graph<T, B>> = None;
        for t in std::iter::once(self).chain(extra.iter().copied()) {
            if let Some(node) = &t.node {
                let g = node.graph();
                graph = match graph {
                    None => Some(g),
                    Some(prev) if prev.same(&g) => Some(prev),
                    Some(prev) if prev.len() >= g.len() => {
                        prev.merge(&g);
                        Some(prev)
                    }
                    Some(prev) => {
                        g.merge(&prev);
                        Some(g)
                    }
                };
            }
        }
        let Some(graph) = graph else {
            return result;
        };
        let mut inputs = Vec::with_capacity(1 + extra.len());
        inputs.push(self.ensure_node(&graph));
        for t in extra {
            inputs.push(t.ensure_node(&graph));
        }
        graph.record(kind, params, inputs, result)
    }

    /// Shared driver for a binary op: broadcast, run the backend, wrap.
    fn binary_op<F>(&self, other: &Self, op: F) -> TensorResult<Self>
    where
        F: FnOnce(&B::Storage, &Layout, &B::Storage, &Layout) -> B::Storage,
    {
        self.check_same_device(other)?;
        let (al, bl) = self.layout.broadcast_pair(&other.layout)?;
        let storage = op(&self.storage, &al, &other.storage, &bl);
        let out_layout = Layout::contiguous(al.shape().clone())?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    /// Shared driver for a unary op.
    fn unary_op<F>(&self, op: F) -> TensorResult<Self>
    where
        F: FnOnce(&B::Storage, &Layout) -> B::Storage,
    {
        let storage = op(&self.storage, &self.layout);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    /// Shared driver for a reduction: validate axes, compute the output dims,
    /// run the backend.
    fn reduce_op<F>(&self, axes: &[usize], op: F) -> TensorResult<Self>
    where
        F: FnOnce(&B::Storage, &Layout, &[usize]) -> B::Storage,
    {
        let out_dims = self.reduced_dims(axes)?;
        let storage = op(&self.storage, &self.layout, axes);
        let out_layout = Layout::contiguous(Shape::new(out_dims)?)?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    /// The shape with `axes` removed, validating each axis is in bounds.
    fn reduced_dims(&self, axes: &[usize]) -> Result<Vec<usize>, TensorError> {
        let dims = self.layout.shape().dims();
        let rank = dims.len();
        for &ax in axes {
            if ax >= rank {
                return Err(TensorError::BadAxis { axis: ax, rank });
            }
        }
        Ok(dims
            .iter()
            .enumerate()
            .filter(|(ax, _)| !axes.contains(ax))
            .map(|(_, &d)| d)
            .collect())
    }

    /// Ensures `self` is contiguous and broadcasts `other` onto its shape,
    /// returning `other`'s broadcast layout. Used by in-place ops.
    fn broadcast_inplace(&mut self, other: &Self) -> TensorResult<Layout> {
        self.check_same_device(other)?;
        if !self.layout.is_contiguous() {
            let compacted = B::compact(&self.storage, &self.layout);
            self.storage = Arc::new(compacted);
            self.layout = Layout::contiguous(self.layout.shape().clone())?;
        }
        Ok(other.layout.broadcast_to(self.layout.shape().dims())?)
    }
}

// --- Numeric: arithmetic, ordering, reductions, matmul --------------------

impl<T: Numeric, B: NumericOps<T>> Tensor<T, B> {
    pub fn add(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::add)?;
        Ok(self.record(OpKind::Add, OpParams::None, &[other], result))
    }

    pub fn sub(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::sub)?;
        Ok(self.record(OpKind::Sub, OpParams::None, &[other], result))
    }

    pub fn mul(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::mul)?;
        Ok(self.record(OpKind::Mul, OpParams::None, &[other], result))
    }

    pub fn div(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::div)?;
        Ok(self.record(OpKind::Div, OpParams::None, &[other], result))
    }

    pub fn rem(&self, other: &Self) -> TensorResult<Self> {
        self.binary_op(other, B::rem)
    }

    pub fn min(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::min)?;
        Ok(self.record(OpKind::Min, OpParams::None, &[other], result))
    }

    pub fn max(&self, other: &Self) -> TensorResult<Self> {
        let result = self.binary_op(other, B::max)?;
        Ok(self.record(OpKind::Max, OpParams::None, &[other], result))
    }

    pub fn clamp(&self, lo: T, hi: T) -> TensorResult<Self> {
        let storage = B::clamp(&self.storage, &self.layout, lo, hi);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::Clamp, OpParams::Scalar2(lo, hi), &[], result))
    }

    pub fn add_scalar(&self, s: T) -> TensorResult<Self> {
        let result = self.scalar_unary(s, |a, al, s| B::add_scalar(a, al, s))?;
        Ok(self.record(OpKind::AddScalar, OpParams::None, &[], result))
    }

    pub fn sub_scalar(&self, s: T) -> TensorResult<Self> {
        let result = self.scalar_unary(s, |a, al, s| B::sub_scalar(a, al, s))?;
        Ok(self.record(OpKind::SubScalar, OpParams::None, &[], result))
    }

    pub fn mul_scalar(&self, s: T) -> TensorResult<Self> {
        let result = self.scalar_unary(s, |a, al, s| B::mul_scalar(a, al, s))?;
        Ok(self.record(OpKind::MulScalar, OpParams::Scalar(s), &[], result))
    }

    pub fn div_scalar(&self, s: T) -> TensorResult<Self> {
        let result = self.scalar_unary(s, |a, al, s| B::div_scalar(a, al, s))?;
        Ok(self.record(OpKind::DivScalar, OpParams::Scalar(s), &[], result))
    }

    pub fn sum(&self, axes: &[usize]) -> TensorResult<Self> {
        let result = self.reduce_op(axes, B::sum)?;
        Ok(self.record(OpKind::Sum, OpParams::Axes(axes.to_vec()), &[], result))
    }

    pub fn prod(&self, axes: &[usize]) -> TensorResult<Self> {
        let result = self.reduce_op(axes, B::prod)?;
        Ok(self.record(OpKind::Prod, OpParams::Axes(axes.to_vec()), &[], result))
    }

    pub fn matmul(&self, other: &Self) -> TensorResult<Self> {
        self.check_same_device(other)?;
        let ad = self.layout.shape().dims();
        let bd = other.layout.shape().dims();
        let a_rank = ad.len();
        let b_rank = bd.len();
        if a_rank < 2 || b_rank < 2 {
            return Err(TensorError::MatmulRank {
                a: a_rank,
                b: b_rank,
            });
        }
        let (m, k_a) = (ad[a_rank - 2], ad[a_rank - 1]);
        let (k_b, n) = (bd[b_rank - 2], bd[b_rank - 1]);
        if k_a != k_b {
            return Err(TensorError::MatmulInner { a: k_a, b: k_b });
        }
        let a_batch = &ad[..a_rank - 2];
        let b_batch = &bd[..b_rank - 2];
        if a_batch != b_batch {
            return Err(TensorError::MatmulBatch {
                a: a_batch.to_vec(),
                b: b_batch.to_vec(),
            });
        }
        let mut out_dims = a_batch.to_vec();
        out_dims.extend([m, n]);
        let storage = B::matmul(&self.storage, &self.layout, &other.storage, &other.layout);
        let out_layout = Layout::contiguous(Shape::new(out_dims)?)?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::Matmul, OpParams::None, &[other], result))
    }

    /// In-place `self += other`. `other` must broadcast onto `self`'s shape.
    pub fn add_(&mut self, other: &Self) -> TensorResult<()> {
        let bl = self.broadcast_inplace(other)?;
        let out = Arc::make_mut(&mut self.storage);
        B::add_inplace(out, &other.storage, &bl);
        Ok(())
    }

    pub fn sub_(&mut self, other: &Self) -> TensorResult<()> {
        let bl = self.broadcast_inplace(other)?;
        let out = Arc::make_mut(&mut self.storage);
        B::sub_inplace(out, &other.storage, &bl);
        Ok(())
    }

    pub fn mul_(&mut self, other: &Self) -> TensorResult<()> {
        let bl = self.broadcast_inplace(other)?;
        let out = Arc::make_mut(&mut self.storage);
        B::mul_inplace(out, &other.storage, &bl);
        Ok(())
    }

    pub fn div_(&mut self, other: &Self) -> TensorResult<()> {
        let bl = self.broadcast_inplace(other)?;
        let out = Arc::make_mut(&mut self.storage);
        B::div_inplace(out, &other.storage, &bl);
        Ok(())
    }

    pub fn rem_(&mut self, other: &Self) -> TensorResult<()> {
        let bl = self.broadcast_inplace(other)?;
        let out = Arc::make_mut(&mut self.storage);
        B::rem_inplace(out, &other.storage, &bl);
        Ok(())
    }

    pub fn add_scalar_(&mut self, s: T) -> TensorResult<()> {
        self.scalar_inplace(s, |a, s| B::add_scalar_inplace(a, s))
    }

    pub fn sub_scalar_(&mut self, s: T) -> TensorResult<()> {
        self.scalar_inplace(s, |a, s| B::sub_scalar_inplace(a, s))
    }

    pub fn mul_scalar_(&mut self, s: T) -> TensorResult<()> {
        self.scalar_inplace(s, |a, s| B::mul_scalar_inplace(a, s))
    }

    pub fn div_scalar_(&mut self, s: T) -> TensorResult<()> {
        self.scalar_inplace(s, |a, s| B::div_scalar_inplace(a, s))
    }

    fn scalar_unary<F>(&self, s: T, op: F) -> TensorResult<Self>
    where
        F: FnOnce(&B::Storage, &Layout, T) -> B::Storage,
    {
        let storage = op(&self.storage, &self.layout, s);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    fn scalar_inplace<F>(&mut self, s: T, op: F) -> TensorResult<()>
    where
        F: FnOnce(&mut B::Storage, T),
    {
        if !self.layout.is_contiguous() {
            let compacted = B::compact(&self.storage, &self.layout);
            self.storage = Arc::new(compacted);
            self.layout = Layout::contiguous(self.layout.shape().clone())?;
        }
        let out = Arc::make_mut(&mut self.storage);
        op(out, s);
        Ok(())
    }
}

// --- Signed: negation, absolute value, signum ----------------------------

impl<T: Signed, B: SignedOps<T>> Tensor<T, B> {
    pub fn neg(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::neg)?;
        Ok(self.record(OpKind::Neg, OpParams::None, &[], result))
    }

    pub fn abs(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::abs)?;
        Ok(self.record(OpKind::Abs, OpParams::None, &[], result))
    }

    pub fn signum(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::signum)?;
        Ok(self.record(OpKind::Signum, OpParams::None, &[], result))
    }
}

// --- Integer: bitwise ops and shifts --------------------------------------

impl<T: Integer, B: IntegerOps<T>> Tensor<T, B> {
    pub fn bitand(&self, other: &Self) -> TensorResult<Self> {
        self.binary_op(other, B::bitand)
    }

    pub fn bitor(&self, other: &Self) -> TensorResult<Self> {
        self.binary_op(other, B::bitor)
    }

    pub fn bitxor(&self, other: &Self) -> TensorResult<Self> {
        self.binary_op(other, B::bitxor)
    }

    pub fn shl(&self, shift: u32) -> TensorResult<Self> {
        let storage = B::shl(&self.storage, &self.layout, shift);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    pub fn shr(&self, shift: u32) -> TensorResult<Self> {
        let storage = B::shr(&self.storage, &self.layout, shift);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Self::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }
}

// --- Float: transcendentals, rounding, mean -------------------------------

impl<T: Float, B: FloatOps<T>> Tensor<T, B> {
    pub fn sqrt(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::sqrt)?;
        Ok(self.record(OpKind::Sqrt, OpParams::None, &[], result))
    }

    pub fn exp(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::exp)?;
        Ok(self.record(OpKind::Exp, OpParams::None, &[], result))
    }

    pub fn ln(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::ln)?;
        Ok(self.record(OpKind::Log, OpParams::None, &[], result))
    }

    pub fn powi(&self, n: i32) -> TensorResult<Self> {
        let storage = B::powi(&self.storage, &self.layout, n);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(
            OpKind::Pow,
            OpParams::Scalar(T::from_f64(n as f64)),
            &[],
            result,
        ))
    }

    pub fn powf(&self, n: T) -> TensorResult<Self> {
        let storage = B::powf(&self.storage, &self.layout, n);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::Pow, OpParams::Scalar(n), &[], result))
    }

    pub fn floor(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::floor)?;
        Ok(self.record(OpKind::Floor, OpParams::None, &[], result))
    }

    pub fn ceil(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::ceil)?;
        Ok(self.record(OpKind::Ceil, OpParams::None, &[], result))
    }

    pub fn round(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::round)?;
        Ok(self.record(OpKind::Round, OpParams::None, &[], result))
    }

    pub fn tanh(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::tanh)?;
        Ok(self.record(OpKind::Tanh, OpParams::None, &[], result))
    }

    pub fn sinh(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::sinh)?;
        Ok(self.record(OpKind::Sinh, OpParams::None, &[], result))
    }

    pub fn cosh(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::cosh)?;
        Ok(self.record(OpKind::Cosh, OpParams::None, &[], result))
    }

    pub fn sin(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::sin)?;
        Ok(self.record(OpKind::Sin, OpParams::None, &[], result))
    }

    pub fn cos(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::cos)?;
        Ok(self.record(OpKind::Cos, OpParams::None, &[], result))
    }

    pub fn tan(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::tan)?;
        Ok(self.record(OpKind::Tan, OpParams::None, &[], result))
    }

    pub fn log2(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::log2)?;
        Ok(self.record(OpKind::Log2, OpParams::None, &[], result))
    }

    pub fn log10(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::log10)?;
        Ok(self.record(OpKind::Log10, OpParams::None, &[], result))
    }

    pub fn exp2(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::exp2)?;
        Ok(self.record(OpKind::Exp2, OpParams::None, &[], result))
    }

    pub fn recip(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::recip)?;
        Ok(self.record(OpKind::Recip, OpParams::None, &[], result))
    }

    pub fn ln_1p(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::ln_1p)?;
        Ok(self.record(OpKind::Ln1p, OpParams::None, &[], result))
    }

    pub fn exp_m1(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::exp_m1)?;
        Ok(self.record(OpKind::Expm1, OpParams::None, &[], result))
    }

    pub fn rsqrt(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::rsqrt)?;
        Ok(self.record(OpKind::Rsqrt, OpParams::None, &[], result))
    }

    pub fn sigmoid(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::sigmoid)?;
        Ok(self.record(OpKind::Sigmoid, OpParams::None, &[], result))
    }

    pub fn relu(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::relu)?;
        Ok(self.record(OpKind::Relu, OpParams::None, &[], result))
    }

    pub fn silu(&self) -> TensorResult<Self> {
        let result = self.unary_op(B::silu)?;
        Ok(self.record(OpKind::Silu, OpParams::None, &[], result))
    }

    pub fn leaky_relu(&self, alpha: T) -> TensorResult<Self> {
        let storage = B::leaky_relu(&self.storage, &self.layout, alpha);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::LeakyRelu, OpParams::Scalar(alpha), &[], result))
    }

    pub fn elu(&self, alpha: T) -> TensorResult<Self> {
        let storage = B::elu(&self.storage, &self.layout, alpha);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::Elu, OpParams::Scalar(alpha), &[], result))
    }

    /// Maximum along `axes` (unrecorded; used to stabilize `softmax`).
    pub fn amax(&self, axes: &[usize]) -> TensorResult<Self> {
        self.reduce_op(axes, B::amax)
    }

    /// Numerically stable softmax along `axis` (a single graph node).
    pub fn softmax(&self, axis: usize) -> TensorResult<Self> {
        let result = {
            let _guard = RecordGuard::disabled();
            let dims = self.shape().dims().to_vec();
            let max = self.amax(&[axis])?.unsqueeze(axis)?.broadcast_to(&dims)?;
            let e = self.sub(&max)?.exp()?;
            let sum = e.sum(&[axis])?.unsqueeze(axis)?.broadcast_to(&dims)?;
            &e / &sum
        };
        Ok(self.record(OpKind::Softmax, OpParams::Axis(axis), &[], result))
    }

    /// Numerically stable log-softmax along `axis` (a single graph node).
    pub fn log_softmax(&self, axis: usize) -> TensorResult<Self> {
        let result = {
            let _guard = RecordGuard::disabled();
            let dims = self.shape().dims().to_vec();
            let max = self.amax(&[axis])?.unsqueeze(axis)?.broadcast_to(&dims)?;
            let shifted = self.sub(&max)?;
            let log_sum = shifted
                .exp()?
                .sum(&[axis])?
                .ln()?
                .unsqueeze(axis)?
                .broadcast_to(&dims)?;
            &shifted - &log_sum
        };
        Ok(self.record(OpKind::LogSoftmax, OpParams::Axis(axis), &[], result))
    }

    /// Mean squared error against `target`, averaged over all elements.
    pub fn mse(&self, target: &Self) -> TensorResult<Self> {
        let result = {
            let _guard = RecordGuard::disabled();
            let axes: Vec<usize> = (0..self.rank()).collect();
            let diff = self.sub(target)?;
            (&diff * &diff).mean(&axes)?
        };
        Ok(self.record(OpKind::Mse, OpParams::None, &[target], result))
    }

    /// Softmax cross-entropy between logits `self` and a one-hot or
    /// probability distribution `target` (same shape, classes on the last
    /// axis), averaged over the batch. Returns a scalar.
    pub fn cross_entropy(&self, target: &Self) -> TensorResult<Self> {
        let result = {
            let _guard = RecordGuard::disabled();
            let axis = self.rank() - 1;
            let lsm = self.log_softmax(axis)?;
            let summed = (&lsm * target).sum(&[axis])?;
            let nll = -&summed;
            let batch_axes: Vec<usize> = (0..axis).collect();
            nll.mean(&batch_axes)?
        };
        Ok(self.record(OpKind::CrossEntropy, OpParams::None, &[target], result))
    }

    pub fn mean(&self, axes: &[usize]) -> TensorResult<Self> {
        let out_dims = self.reduced_dims(axes)?;
        let storage = B::mean(&self.storage, &self.layout, axes);
        let out_layout = Layout::contiguous(Shape::new(out_dims)?)?;
        let result = Self::from_parts(Arc::new(storage), out_layout, self.device.clone());
        Ok(self.record(OpKind::Mean, OpParams::Axes(axes.to_vec()), &[], result))
    }
}

// --- Comparisons (write bool) ---------------------------------------------

macro_rules! impl_cmp_op {
    ($method:ident, $backend:ident) => {
        pub fn $method(&self, other: &Self) -> TensorResult<Tensor<bool, B>> {
            self.check_same_device(other)?;
            let (al, bl) = self.layout.broadcast_pair(&other.layout)?;
            let storage = B::$backend(&self.storage, &al, &other.storage, &bl);
            let out_layout = Layout::contiguous(al.shape().clone())?;
            Ok(Tensor::from_parts(
                Arc::new(storage),
                out_layout,
                self.device.clone(),
            ))
        }
    };
}

impl<T: Element, B: EqOps<T>> Tensor<T, B> {
    impl_cmp_op!(eq, eq);
    impl_cmp_op!(ne, ne);
}

impl<T: Numeric, B: OrdOps<T>> Tensor<T, B> {
    impl_cmp_op!(lt, lt);
    impl_cmp_op!(le, le);
    impl_cmp_op!(gt, gt);
    impl_cmp_op!(ge, ge);
}

// --- Float predicates (write bool) ----------------------------------------

impl<T: Float, B: FloatPredicateOps<T>> Tensor<T, B> {
    pub fn is_nan(&self) -> TensorResult<Tensor<bool, B>> {
        let storage = B::is_nan(&self.storage, &self.layout);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Tensor::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }

    pub fn is_finite(&self) -> TensorResult<Tensor<bool, B>> {
        let storage = B::is_finite(&self.storage, &self.layout);
        let out_layout = Layout::contiguous(self.layout.shape().clone())?;
        Ok(Tensor::from_parts(
            Arc::new(storage),
            out_layout,
            self.device.clone(),
        ))
    }
}

// --- Select ---------------------------------------------------------------

impl<B: Backend<bool>> Tensor<bool, B> {
    /// Picks `a` where `self` is true, `b` otherwise, broadcasting all three.
    pub fn select<T: Element>(
        &self,
        a: &Tensor<T, B>,
        b: &Tensor<T, B>,
    ) -> TensorResult<Tensor<T, B>>
    where
        B: SelectOps<T> + Backend<T> + CastOps<bool, T>,
    {
        self.check_same_device_as(a)?;
        self.check_same_device_as(b)?;

        // Broadcast cond and a to a common shape, then with b.
        let (cond_l, _) = self.layout.broadcast_pair(a.layout())?;
        let (cond_l, b_l) = cond_l.broadcast_pair(b.layout())?;
        let target = cond_l.shape().dims().to_vec();
        let a_l = a.layout().broadcast_to(&target)?;

        let storage = B::select(&self.storage, &cond_l, &a.storage, &a_l, &b.storage, &b_l);
        let out_layout = Layout::contiguous(cond_l.shape().clone())?;
        let result = Tensor::from_parts(Arc::new(storage), out_layout, self.device.clone());

        // Gradient flows to `a` and `b` masked by `cond`; record the float mask
        // as a constant leaf so the backward pass can read it.
        let mask = self.cast::<T>()?;
        Ok(a.record(OpKind::Select, OpParams::None, &[b, &mask], result))
    }
}

// --- Operator traits ------------------------------------------------------

macro_rules! impl_binary_op {
    ($trait:ident, $method:ident) => {
        impl<T: Numeric, B: NumericOps<T>> $trait for &Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: Self) -> Self::Output {
                Tensor::$method(self, rhs).expect(concat!(
                    "tensor ",
                    stringify!($method),
                    " failed"
                ))
            }
        }
        impl<T: Numeric, B: NumericOps<T>> $trait for Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: Self) -> Self::Output {
                Tensor::$method(&self, &rhs).expect(concat!(
                    "tensor ",
                    stringify!($method),
                    " failed"
                ))
            }
        }
    };
}

macro_rules! impl_scalar_op {
    ($trait:ident, $method:ident, $scalar:ident) => {
        impl<T: Numeric, B: NumericOps<T>> $trait<T> for &Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: T) -> Self::Output {
                Tensor::$scalar(self, rhs).expect(concat!(
                    "tensor ",
                    stringify!($scalar),
                    " failed"
                ))
            }
        }
        impl<T: Numeric, B: NumericOps<T>> $trait<T> for Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: T) -> Self::Output {
                Tensor::$scalar(&self, rhs).expect(concat!(
                    "tensor ",
                    stringify!($scalar),
                    " failed"
                ))
            }
        }
    };
}

macro_rules! impl_bitwise_op {
    ($trait:ident, $method:ident) => {
        impl<T: Integer, B: IntegerOps<T>> $trait for &Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: Self) -> Self::Output {
                Tensor::$method(self, rhs).expect(concat!(
                    "tensor ",
                    stringify!($method),
                    " failed"
                ))
            }
        }
        impl<T: Integer, B: IntegerOps<T>> $trait for Tensor<T, B> {
            type Output = Tensor<T, B>;
            fn $method(self, rhs: Self) -> Self::Output {
                Tensor::$method(&self, &rhs).expect(concat!(
                    "tensor ",
                    stringify!($method),
                    " failed"
                ))
            }
        }
    };
}

macro_rules! impl_assign_op {
    ($trait:ident, $method:ident, $inplace:ident) => {
        impl<T: Numeric, B: NumericOps<T>> $trait<Tensor<T, B>> for Tensor<T, B> {
            fn $method(&mut self, rhs: Tensor<T, B>) {
                self.$inplace(&rhs)
                    .expect(concat!("tensor ", stringify!($inplace), " failed"))
            }
        }
        impl<T: Numeric, B: NumericOps<T>> $trait<&Tensor<T, B>> for Tensor<T, B> {
            fn $method(&mut self, rhs: &Tensor<T, B>) {
                self.$inplace(rhs)
                    .expect(concat!("tensor ", stringify!($inplace), " failed"))
            }
        }
    };
}

macro_rules! impl_scalar_assign_op {
    ($trait:ident, $method:ident, $inplace:ident) => {
        impl<T: Numeric, B: NumericOps<T>> $trait<T> for Tensor<T, B> {
            fn $method(&mut self, rhs: T) {
                self.$inplace(rhs)
                    .expect(concat!("tensor ", stringify!($inplace), " failed"))
            }
        }
    };
}

impl_binary_op!(Add, add);
impl_binary_op!(Sub, sub);
impl_binary_op!(Mul, mul);
impl_binary_op!(Div, div);
impl_binary_op!(Rem, rem);

impl_scalar_op!(Add, add, add_scalar);
impl_scalar_op!(Sub, sub, sub_scalar);
impl_scalar_op!(Mul, mul, mul_scalar);
impl_scalar_op!(Div, div, div_scalar);

impl<T: Signed, B: SignedOps<T>> Neg for &Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn neg(self) -> Self::Output {
        Tensor::neg(self).expect("tensor neg failed")
    }
}
impl<T: Signed, B: SignedOps<T>> Neg for Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn neg(self) -> Self::Output {
        Tensor::neg(&self).expect("tensor neg failed")
    }
}

impl_bitwise_op!(BitAnd, bitand);
impl_bitwise_op!(BitOr, bitor);
impl_bitwise_op!(BitXor, bitxor);

impl<T: Integer, B: IntegerOps<T>> Shl<u32> for &Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn shl(self, rhs: u32) -> Self::Output {
        Tensor::shl(self, rhs).expect("tensor shl failed")
    }
}
impl<T: Integer, B: IntegerOps<T>> Shl<u32> for Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn shl(self, rhs: u32) -> Self::Output {
        Tensor::shl(&self, rhs).expect("tensor shl failed")
    }
}
impl<T: Integer, B: IntegerOps<T>> Shr<u32> for &Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn shr(self, rhs: u32) -> Self::Output {
        Tensor::shr(self, rhs).expect("tensor shr failed")
    }
}
impl<T: Integer, B: IntegerOps<T>> Shr<u32> for Tensor<T, B> {
    type Output = Tensor<T, B>;
    fn shr(self, rhs: u32) -> Self::Output {
        Tensor::shr(&self, rhs).expect("tensor shr failed")
    }
}

impl_assign_op!(AddAssign, add_assign, add_);
impl_assign_op!(SubAssign, sub_assign, sub_);
impl_assign_op!(MulAssign, mul_assign, mul_);
impl_assign_op!(DivAssign, div_assign, div_);
impl_assign_op!(RemAssign, rem_assign, rem_);

impl_scalar_assign_op!(AddAssign, add_assign, add_scalar_);
impl_scalar_assign_op!(SubAssign, sub_assign, sub_scalar_);
impl_scalar_assign_op!(MulAssign, mul_assign, mul_scalar_);
impl_scalar_assign_op!(DivAssign, div_assign, div_scalar_);

#[cfg(test)]
mod tests;
