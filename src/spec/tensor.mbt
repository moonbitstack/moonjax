// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Structured error category raised by shape, rank, axis, or trace checks.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  ShapeMismatch(String)
  RankMismatch(String)
  InvalidAxis(String)
  NonDifferentiable(String)
  UnsupportedPrimitive(String)
  TraceEscape(String)
  InvalidArgument(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    ShapeMismatch(m) => logger.write_string("ShapeMismatch(\{m})")
    RankMismatch(m) => logger.write_string("RankMismatch(\{m})")
    InvalidAxis(m) => logger.write_string("InvalidAxis(\{m})")
    NonDifferentiable(m) => logger.write_string("NonDifferentiable(\{m})")
    UnsupportedPrimitive(m) => logger.write_string("UnsupportedPrimitive(\{m})")
    TraceEscape(m) => logger.write_string("TraceEscape(\{m})")
    InvalidArgument(m) => logger.write_string("InvalidArgument(\{m})")
  }
}

///|
/// Numeric element types supported by `Tensor`.
#derive(Eq, @debug.Debug)
pub(all) enum DType {
  F64
  F32
  F16
  Bf16
  F8E4M3
  F8E5M2
  I32
  Bool
  C64
  C128
}

///|
/// Converts `DType` to the underlying `@moonvec.DType`.
pub fn DType::to_vec(self : DType) -> @moonvec.DType {
  match self {
    F64 => @moonvec.F64
    F32 => @moonvec.F32
    F16 => @moonvec.F16
    Bf16 => @moonvec.Bf16
    F8E4M3 => @moonvec.F8E4M3
    F8E5M2 => @moonvec.F8E5M2
    I32 => @moonvec.I32
    Bool => @moonvec.Bool
    C64 => @moonvec.C64
    C128 => @moonvec.C128
  }
}

///|
/// Converts `@moonvec.DType` to `DType`.
pub fn DType::from_vec(dt : @moonvec.DType) -> DType {
  match dt {
    @moonvec.F32 => F32
    @moonvec.F16 => F16
    @moonvec.Bf16 => Bf16
    @moonvec.F8E4M3 => F8E4M3
    @moonvec.F8E5M2 => F8E5M2
    @moonvec.I32 => I32
    @moonvec.Bool => Bool
    @moonvec.C64 => C64
    @moonvec.C128 => C128
    _ => F64
  }
}

///|
/// 3-state differentiable Tensor: `Eager` (`moonvec.NDArray`), `Symbolic` (shape-only), or `Traced` (active trace node).
pub(all) enum Tensor {
  Eager(@moonvec.NDArray)
  Symbolic(ShapedArray)
  Traced(TracerHandle)
}

///|
/// Zero-copy wrapper around an existing `@moonvec.NDArray`.
pub fn Tensor::from_layout(nd : @moonvec.NDArray) -> Tensor {
  Eager(nd)
}

///|
/// Creates a rank-0 scalar `Eager` tensor.
pub fn Tensor::scalar(v : Double) -> Tensor {
  let arr = @moonvec.from_doubles([v], [], dtype=@moonvec.F64) catch {
    _ => abort("unreachable scalar error")
  }
  Eager(arr)
}

///|
/// Creates an `Eager` tensor from row-major `Double` values and optional `shape`/`dtype`.
pub fn Tensor::from_array(
  vals : Array[Double],
  shape~ : Array[Int32] = [vals.length()],
  dtype~ : DType = F64,
) -> Tensor raise Refused {
  let arr = @moonvec.from_doubles(vals, shape, dtype=dtype.to_vec()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  Eager(arr)
}

///|
/// Creates an `Eager` zero-filled tensor.
pub fn Tensor::zeros(
  shape : Array[Int32],
  dtype~ : DType = F64,
) -> Tensor raise Refused {
  let arr = @moonvec.zeros(shape, dtype=dtype.to_vec()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  Eager(arr)
}

///|
/// Creates an `Eager` one-filled tensor.
pub fn Tensor::ones(
  shape : Array[Int32],
  dtype~ : DType = F64,
) -> Tensor raise Refused {
  let arr = @moonvec.ones(shape, dtype=dtype.to_vec()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  Eager(arr)
}

///|
/// Creates a zero-allocation `Symbolic` placeholder tensor for shape inference and tracing.
pub fn Tensor::symbolic(shape : Array[Int32], dtype~ : DType = F64) -> Tensor {
  Symbolic(ShapedArray::new(shape, dtype~))
}

///|
/// Returns the abstract value (`shape`, `dtype`) of any tensor state.
pub fn Tensor::aval(self : Tensor) -> ShapedArray {
  match self {
    Eager(a) => ShapedArray::new(a.shape(), dtype=DType::from_vec(a.dtype()))
    Symbolic(s) => s
    Traced(h) => h.aval
  }
}

///|
/// Returns tensor shape dimensions.
pub fn Tensor::shape(self : Tensor) -> Array[Int32] {
  self.aval().shape
}

///|
/// Returns tensor rank.
pub fn Tensor::ndim(self : Tensor) -> Int32 {
  self.shape().length()
}

///|
/// Returns total number of elements.
pub fn Tensor::size(self : Tensor) -> Int32 {
  self.aval().size()
}

///|
/// Returns element dtype.
pub fn Tensor::dtype(self : Tensor) -> DType {
  self.aval().dtype
}

///|
/// Materializes underlying `@moonvec.NDArray` for `Eager` tensors.
pub fn Tensor::to_ndarray(self : Tensor) -> @moonvec.NDArray raise Refused {
  match self {
    Eager(a) => a
    Symbolic(_) => raise TraceEscape("cannot materialise Symbolic tensor")
    Traced(_) => raise TraceEscape("cannot materialise Traced tensor")
  }
}

///|
/// Materializes row-major `Double` array copy.
pub fn Tensor::to_doubles(self : Tensor) -> Array[Double] raise Refused {
  let arr = self.to_ndarray()
  arr.to_doubles() catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Extracts the single scalar value from a 1-element tensor.
pub fn Tensor::item(self : Tensor) -> Double raise Refused {
  let ds = self.to_doubles()
  if ds.length() != 1 {
    raise ShapeMismatch(
      "item() requires a 1-element tensor, got \{ds.length()}",
    )
  }
  ds[0]
}

///|
pub impl Add for Tensor with fn add(self, other) {
  unsafe_dispatch(Add, [self, other])
}

///|
pub impl Sub for Tensor with fn sub(self, other) {
  unsafe_dispatch(Sub, [self, other])
}

///|
pub impl Mul for Tensor with fn mul(self, other) {
  unsafe_dispatch(Mul, [self, other])
}

///|
pub impl Div for Tensor with fn div(self, other) {
  unsafe_dispatch(Div, [self, other])
}

///|
pub impl Neg for Tensor with fn neg(self) {
  unsafe_dispatch(Neg, [self])
}

///|
/// Elementwise exponential `exp(x)`.
pub fn Tensor::exp(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Exp, [self])
}

///|
/// Elementwise natural logarithm `log(x)`.
pub fn Tensor::log(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Log, [self])
}

///|
/// Elementwise hyperbolic tangent `tanh(x)`.
pub fn Tensor::tanh(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Tanh, [self])
}

///|
/// Elementwise sine `sin(x)`.
pub fn Tensor::sin(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sin, [self])
}

///|
/// Elementwise cosine `cos(x)`.
pub fn Tensor::cos(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Cos, [self])
}

///|
/// Elementwise square root `sqrt(x)`.
pub fn Tensor::sqrt(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sqrt, [self])
}

///|
/// Elementwise absolute value `|x|`.
pub fn Tensor::abs(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Abs, [self])
}

///|
/// Elementwise ReLU `max(x, 0)`.
pub fn Tensor::relu(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Relu, [self])
}

///|
/// Elementwise logistic sigmoid `1 / (1 + exp(-x))`.
pub fn Tensor::sigmoid(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sigmoid, [self])
}

///|
/// Elementwise scalar power `x^p`.
pub fn Tensor::pow_scalar(self : Tensor, p : Double) -> Tensor raise Refused {
  dispatch_prim(Pow(p), [self])
}

///|
/// Blocks gradient flow across this node (identity in forward pass).
pub fn Tensor::stop_gradient(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(StopGrad, [self])
}

///|
/// Sum reduction over all elements or along optional `axis`.
pub fn Tensor::sum(self : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(Sum(axis), [self])
}

///|
/// Mean reduction over all elements or along optional `axis`.
pub fn Tensor::mean(self : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(Mean(axis), [self])
}

///|
/// 2D matrix multiplication.
pub fn Tensor::matmul(self : Tensor, other : Tensor) -> Tensor raise Refused {
  dispatch_prim(MatMul, [self, other])
}

///|
/// Permutes tensor axes (defaults to 2D transpose when `axes` is empty).
pub fn Tensor::transpose(
  self : Tensor,
  axes~ : Array[Int32] = [],
) -> Tensor raise Refused {
  let ax = if axes.length() == 0 && self.ndim() == 2 { [1, 0] } else { axes }
  dispatch_prim(Transpose(ax), [self])
}

///|
/// Reshapes tensor to `shape` with identical element count.
pub fn Tensor::reshape(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise Refused {
  dispatch_prim(Reshape(shape), [self])
}

///|
/// Broadcasts tensor to `shape`.
pub fn Tensor::broadcast_to(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise Refused {
  dispatch_prim(Broadcast(shape), [self])
}

///|
/// Casts element dtype.
pub fn Tensor::cast(self : Tensor, dtype~ : DType) -> Tensor raise Refused {
  dispatch_prim(Cast(dtype), [self])
}

///|
/// Slices `[start, end)` along `axis`.
pub fn Tensor::slice_axis(
  self : Tensor,
  start~ : Int32,
  end~ : Int32,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(Slice(start~, end~, axis~), [self])
}

///|
/// Slice shorthand `x[start:end]` along axis 0.
#alias("_[_:_]")
pub fn Tensor::slice_view(
  self : Tensor,
  start? : Int32,
  end? : Int32,
) -> Tensor raise Refused {
  let dim = self.shape()[0]
  let s = start.unwrap_or(0)
  let e = end.unwrap_or(dim)
  self.slice_axis(start=s, end=e, axis=0)
}

///|
/// Indexing shorthand `x[idx]` along axis 0 (supports negative indices).
#alias("_[_]")
pub fn Tensor::at_axis0(self : Tensor, idx : Int32) -> Tensor raise Refused {
  let sh = self.shape()
  if sh.length() == 0 {
    raise RankMismatch("cannot index scalar tensor")
  }
  let ix = if idx < 0 { idx + sh[0] } else { idx }
  let sliced = self.slice_axis(start=ix, end=ix + 1, axis=0)
  let out_sh = sh[1:].to_owned()
  sliced.reshape(out_sh)
}

///|
/// Elementwise conditional select `cond ? on_true : on_false`.
pub fn select(
  cond : Tensor,
  on_true : Tensor,
  on_false : Tensor,
) -> Tensor raise Refused {
  dispatch_prim(Select, [cond, on_true, on_false])
}

///|
/// Structural descriptor of a flattened `Pytree`.
#derive(Eq, @debug.Debug)
pub(all) enum TreeDef {
  Leaf
  Node(kind~ : String, keys~ : Array[String], children~ : Array[TreeDef])
}

///|
/// Open Pytree contract for flattening/unflattening arbitrary nested containers across transforms.
pub(open) trait Pytree {
  fn flatten(Self) -> (Array[Tensor], TreeDef)
  fn unflatten(TreeDef, ArrayView[Tensor]) -> Self raise Refused
}

///|
pub impl Pytree for Tensor with fn flatten(self) {
  ([self], Leaf)
}

///|
pub impl Pytree for Tensor with fn unflatten(def, leaves) {
  match def {
    Leaf =>
      if leaves.length() == 1 {
        leaves[0]
      } else {
        raise InvalidArgument("expected 1 leaf for Tensor")
      }
    _ => raise InvalidArgument("expected Leaf TreeDef for Tensor")
  }
}

///|
pub impl Pytree for Array[Tensor] with fn flatten(self) {
  let children : Array[TreeDef] = []
  for _ in self {
    children.push(Leaf)
  }
  (self.copy(), Node(kind="array", keys=[], children~))
}

///|
pub impl Pytree for Array[Tensor] with fn unflatten(def, leaves) {
  match def {
    Node(kind="array", children~, ..) => {
      if leaves.length() != children.length() {
        raise InvalidArgument("array pytree leaf count mismatch")
      }
      leaves.to_owned()
    }
    _ => raise InvalidArgument("expected array TreeDef")
  }
}

///|
fn count_leaves(def : TreeDef) -> Int32 {
  match def {
    Leaf => 1
    Node(children~, ..) => {
      let mut s = 0
      for c in children {
        s = s + count_leaves(c)
      }
      s
    }
  }
}

///|
pub impl[A : Pytree, B : Pytree] Pytree for (A, B) with fn flatten(self) {
  let (la, da) = A::flatten(self.0)
  let (lb, db) = B::flatten(self.1)
  let out : Array[Tensor] = []
  for x in la {
    out.push(x)
  }
  for x in lb {
    out.push(x)
  }
  (out, Node(kind="tuple2", keys=[], children=[da, db]))
}

///|
pub impl[A : Pytree, B : Pytree] Pytree for (A, B) with fn unflatten(
  def,
  leaves,
) {
  match def {
    Node(kind="tuple2", children~, ..) => {
      if children.length() != 2 {
        raise InvalidArgument("expected 2 children in tuple2")
      }
      let na = count_leaves(children[0])
      let a = A::unflatten(children[0], leaves[:na])
      let b = B::unflatten(children[1], leaves[na:])
      (a, b)
    }
    _ => raise InvalidArgument("expected tuple2 TreeDef")
  }
}

///|
pub impl Pytree for Map[String, Tensor] with fn flatten(self) {
  let keys : Array[String] = []
  for k in self.keys() {
    keys.push(k)
  }
  keys.sort()
  let leaves : Array[Tensor] = []
  let children : Array[TreeDef] = []
  for k in keys {
    leaves.push(self[k])
    children.push(Leaf)
  }
  (leaves, Node(kind="map", keys~, children~))
}

///|
pub impl Pytree for Map[String, Tensor] with fn unflatten(def, leaves) {
  match def {
    Node(kind="map", keys~, children~) => {
      if keys.length() != children.length() || leaves.length() != keys.length() {
        raise InvalidArgument("map pytree leaf count mismatch")
      }
      let out : Map[String, Tensor] = Map([])
      for i = 0; i < keys.length(); i = i + 1 {
        out[keys[i]] = leaves[i]
      }
      out
    }
    _ => raise InvalidArgument("expected map TreeDef")
  }
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn flatten(
  self,
) {
  let (la, da) = A::flatten(self.0)
  let (lb, db) = B::flatten(self.1)
  let (lc, dc) = C::flatten(self.2)
  let out : Array[Tensor] = []
  for x in la {
    out.push(x)
  }
  for x in lb {
    out.push(x)
  }
  for x in lc {
    out.push(x)
  }
  (out, Node(kind="tuple3", keys=[], children=[da, db, dc]))
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn unflatten(
  def,
  leaves,
) {
  match def {
    Node(kind="tuple3", children~, ..) => {
      if children.length() != 3 {
        raise InvalidArgument("expected 3 children in tuple3")
      }
      let na = count_leaves(children[0])
      let nb = count_leaves(children[1])
      let a = A::unflatten(children[0], leaves[:na])
      let b = B::unflatten(children[1], leaves[na:na + nb])
      let c = C::unflatten(children[2], leaves[na + nb:])
      (a, b, c)
    }
    _ => raise InvalidArgument("expected tuple3 TreeDef")
  }
}

///|
/// Flattens a `Pytree` into `(leaves, TreeDef)`.
pub fn[T : Pytree] tree_flatten(x : T) -> (Array[Tensor], TreeDef) {
  T::flatten(x)
}

///|
/// Reconstructs a `Pytree` from its `TreeDef` and replacement leaf slice.
pub fn[T : Pytree] tree_unflatten(
  def : TreeDef,
  leaves : ArrayView[Tensor],
) -> T raise Refused {
  T::unflatten(def, leaves)
}

///|
/// Extracts flat leaf array from a `Pytree`.
pub fn[T : Pytree] tree_leaves(x : T) -> Array[Tensor] {
  T::flatten(x).0
}

///|
/// Applies `f` to every tensor leaf preserving container structure.
pub fn[T : Pytree] tree_map(
  f : (Tensor) -> Tensor raise Refused,
  x : T,
) -> T raise Refused {
  let (leaves, def) = T::flatten(x)
  let mapped : Array[Tensor] = []
  for l in leaves {
    mapped.push(f(l))
  }
  T::unflatten(def, mapped[:])
}
