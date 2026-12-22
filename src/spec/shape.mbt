// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Static or bounded symbolic tensor dimension for dynamic-shape tracing.
#derive(Eq, @debug.Debug)
pub(all) enum SymDim {
  Static(Int32)
  Dynamic(name~ : String, min~ : Int32, max~ : Int32)
}

///|
/// Symbolic shape vector combining static and bounded dynamic dimensions.
#derive(Eq, @debug.Debug)
pub(all) struct SymShape {
  dims : Array[SymDim]
  dtype : DType
}

///|
/// Validates a concrete shape against this `SymShape` specification.
pub fn SymShape::matches(self : SymShape, shape : Array[Int32]) -> Bool {
  if self.dims.length() != shape.length() {
    return false
  }
  for i = 0; i < shape.length(); i = i + 1 {
    match self.dims[i] {
      Static(n) => if shape[i] != n { return false }
      Dynamic(min~, max~, ..) =>
        if shape[i] < min || shape[i] > max {
          return false
        }
    }
  }
  true
}

///|
/// Abstract shape and dtype descriptor carried by `Symbolic` and `Traced` tensors.
#derive(Eq, @debug.Debug)
pub(all) struct ShapedArray {
  shape : Array[Int32]
  dtype : DType
}

///|
/// Creates a `ShapedArray` from shape dimensions and element `dtype`.
pub fn ShapedArray::new(
  shape : Array[Int32],
  dtype~ : DType = F64,
) -> ShapedArray {
  { shape: shape.copy(), dtype, }
}

///|
/// Tensor rank (number of axes).
pub fn ShapedArray::ndim(self : ShapedArray) -> Int32 {
  self.shape.length()
}

///|
/// Total number of scalar elements.
pub fn ShapedArray::size(self : ShapedArray) -> Int32 {
  let mut p = 1
  for d in self.shape {
    p = p * d
  }
  p
}

///|
/// Computes broadcast output abstract value of two operands.
pub fn ShapedArray::broadcast_with(
  self : ShapedArray,
  other : ShapedArray,
) -> ShapedArray raise Refused {
  let shape = @moonvec.broadcast_shape(self.shape, other.shape) catch {
    err => raise ShapeMismatch("\{err}")
  }
  let dtype = if self.dtype == F64 || other.dtype == F64 {
    F64
  } else {
    self.dtype
  }
  { shape, dtype, }
}

///|
/// Broadcasts two concrete shapes under NumPy/JAX right-aligned rules.
pub fn broadcast_shapes(
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise Refused {
  @moonvec.broadcast_shape(a, b) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Handle identifying a traced value at a specific trace stack level.
#derive(Eq, @debug.Debug)
pub(all) struct TracerHandle {
  id : Int32
  level : Int32
  aval : ShapedArray
}

///|
/// Open handler interface pushed onto the dynamic tracing stack.
pub(open) trait TraceHandler {
  fn level(Self) -> Int32
  fn apply_prim(Self, PrimOp, Array[Tensor]) -> Tensor raise Refused
}

///|
let active_handlers : Array[&TraceHandler] = []

///|
/// Pushes a `TraceHandler` onto the active dynamic trace stack.
pub fn push_handler(handler : &TraceHandler) -> Unit {
  active_handlers.push(handler)
}

///|
/// Pops the top `TraceHandler` from the active dynamic trace stack.
pub fn pop_handler() -> Unit {
  let _ = active_handlers.pop()
}

///|
/// Returns the level of the top active `TraceHandler`, or `0` when eager.
pub fn current_level() -> Int32 {
  if active_handlers.is_empty() {
    0
  } else {
    active_handlers[active_handlers.length() - 1].level()
  }
}

///|
fn max_trace_level(args : Array[Tensor]) -> Int32 {
  let mut lv = 0
  for a in args {
    match a {
      Traced(h) => if h.level > lv { lv = h.level }
      _ => ()
    }
  }
  lv
}

///|
fn find_handler(target_level : Int32) -> &TraceHandler? {
  let mut i = active_handlers.length() - 1
  while i >= 0 {
    if active_handlers[i].level() == target_level {
      return Some(active_handlers[i])
    }
    i = i - 1
  }
  None
}

///|
fn prod(shape : Array[Int32]) -> Int32 {
  let mut p = 1
  for d in shape {
    p = p * d
  }
  p
}

///|
fn norm_axis(axis : Int32, ndim : Int32) -> Int32 raise Refused {
  let a = if axis < 0 { axis + ndim } else { axis }
  if a < 0 || a >= ndim {
    raise InvalidAxis("axis \{axis} out of range for ndim \{ndim}")
  }
  a
}

///|
fn row_major_strides(shape : Array[Int32]) -> Array[Int32] {
  let n = shape.length()
  let s = Array::make(n, 1)
  let mut i = n - 2
  while i >= 0 {
    s[i] = s[i + 1] * shape[i + 1]
    i = i - 1
  }
  s
}

///|
fn nd_to_doubles(nd : @moonvec.NDArray) -> Array[Double] raise Refused {
  nd.to_doubles() catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Infers output `ShapedArray` for extended primitive operations.
pub fn infer_aval_ext(
  op : PrimOp,
  args : Array[Tensor],
) -> ShapedArray raise Refused {
  match op {
    Cast(dt) => ShapedArray::new(args[0].shape(), dtype=dt)
    Slice(start~, end~, axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      let dim = sh[ax]
      let s = if start < 0 { 0 } else if start > dim { dim } else { start }
      let e = if end < s { s } else if end > dim { dim } else { end }
      sh[ax] = e - s
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Concat(axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      let mut total = 0
      for a in args {
        total = total + a.shape()[ax]
      }
      sh[ax] = total
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Pad(before~, after~, axis~, ..) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      sh[ax] = sh[ax] + before + after
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Gather(indices~, axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      sh[ax] = indices.length()
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    ScatterAdd(..) => args[0].aval()
    Conv1d(stride~, padding~, dilation~, ..) => {
      let xsh = args[0].shape()
      let wsh = args[1].shape()
      let l_out = conv1d_out_len(xsh[2], wsh[2], stride, padding, dilation)
      ShapedArray::new([xsh[0], wsh[0], l_out], dtype=args[0].dtype())
    }
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, ..) => {
      let xsh = args[0].shape()
      let wsh = args[1].shape()
      let h_out = conv1d_out_len(xsh[2], wsh[2], stride_h, pad_h, dil_h)
      let w_out = conv1d_out_len(xsh[3], wsh[3], stride_w, pad_w, dil_w)
      ShapedArray::new([xsh[0], wsh[0], h_out, w_out], dtype=args[0].dtype())
    }
    ReduceWindow(window~, stride~, padding~, ..) => {
      let sh = args[0].shape()
      sh[sh.length() - 1] = conv1d_out_len(
        sh[sh.length() - 1],
        window,
        stride,
        padding,
        1,
      )
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Einsum(spec~) => {
      let nds = args.map(a => {
        @moonvec.zeros(a.shape(), dtype=a.dtype().to_vec()) catch {
          _ => abort("einsum shape inference error")
        }
      })
      let out = @moonvec.einsum(spec[:], nds) catch {
        err => raise ShapeMismatch("\{err}")
      }
      ShapedArray::new(out.shape(), dtype=args[0].dtype())
    }
    LogSumExp(axis~) =>
      match axis {
        None => ShapedArray::new([], dtype=args[0].dtype())
        Some(a) => {
          let sh = args[0].shape()
          let ax = norm_axis(a, sh.length())
          let out : Array[Int32] = []
          for i = 0; i < sh.length(); i = i + 1 {
            if i != ax {
              out.push(sh[i])
            }
          }
          ShapedArray::new(out, dtype=args[0].dtype())
        }
      }
    LogSumExpPair => args[0].aval().broadcast_with(args[1].aval())
    Softplus | Log1p | Expm1 | Cholesky => args[0].aval()
    SolveTriangular(..) => args[1].aval()
    SvdValues => {
      let sh = args[0].shape()
      let m = if sh[0] < sh[1] { sh[0] } else { sh[1] }
      ShapedArray::new([m], dtype=args[0].dtype())
    }
    Rfft => ShapedArray::new([args[0].shape()[0] / 2 + 1, 2], dtype=F64)
    Irfft(n~) => ShapedArray::new([n], dtype=F64)
    CustomVjp(id~) => {
      let entry = lookup_custom_vjp(id)
      let eargs = args.map(a => {
        Tensor::zeros(a.shape(), dtype=a.dtype()) catch {
          _ => a
        }
      })
      (entry.fwd)(eargs).0.aval()
    }
    CustomJvp(id~) => {
      let entry = lookup_custom_jvp(id)
      let eargs = args.map(a => {
        Tensor::zeros(a.shape(), dtype=a.dtype()) catch {
          _ => a
        }
      })
      (entry.fwd)(eargs).aval()
    }
    _ => args[0].aval()
  }
}

///|
/// Infers output `ShapedArray` for any primitive without allocating data buffers.
pub fn infer_aval(
  op : PrimOp,
  args : Array[Tensor],
) -> ShapedArray raise Refused {
  match op {
    Neg
    | Exp
    | Log
    | Tanh
    | Sin
    | Cos
    | Sqrt
    | Abs
    | Relu
    | Sigmoid
    | StopGrad
    | Pow(_) => args[0].aval()
    Add | Sub | Mul | Div => args[0].aval().broadcast_with(args[1].aval())
    Select => args[1].aval().broadcast_with(args[2].aval())
    Reshape(sh) => ShapedArray::new(sh, dtype=args[0].dtype())
    Broadcast(sh) => ShapedArray::new(sh, dtype=args[0].dtype())
    Transpose(axes) => {
      let s = args[0].shape()
      if axes.length() == 0 && s.length() == 2 {
        ShapedArray::new([s[1], s[0]], dtype=args[0].dtype())
      } else {
        let out : Array[Int32] = []
        for ax in axes {
          out.push(s[ax])
        }
        ShapedArray::new(out, dtype=args[0].dtype())
      }
    }
    Sum(ax) | Mean(ax) =>
      match ax {
        None => ShapedArray::new([], dtype=args[0].dtype())
        Some(a) => {
          let s = args[0].shape()
          let out : Array[Int32] = []
          for i = 0; i < s.length(); i = i + 1 {
            if i != a {
              out.push(s[i])
            }
          }
          ShapedArray::new(out, dtype=args[0].dtype())
        }
      }
    MatMul => {
      let a = args[0].shape()
      let b = args[1].shape()
      if a.length() != 2 || b.length() != 2 || a[1] != b[0] {
        raise ShapeMismatch("matmul shape mismatch")
      }
      ShapedArray::new([a[0], b[1]], dtype=args[0].dtype())
    }
    Custom(_) => args[0].aval()
    other => infer_aval_ext(other, args)
  }
}
