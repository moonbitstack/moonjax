// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// 3-state differentiable Tensor: `Eager` (`moonvec.NDArray`), `Symbolic` (shape-only), or `Traced` (active trace node).
pub(all) enum Tensor {
  Eager(@moonvec.NDArray)
  Symbolic(ShapedArray)
  Traced(TracerHandle)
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
