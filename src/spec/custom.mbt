// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Core primitive operation vocabulary dispatched through `TraceHandler`.
#derive(Eq, @debug.Debug)
pub(all) enum PrimOp {
  Neg
  Exp
  Log
  Tanh
  Sin
  Cos
  Sqrt
  Abs
  Relu
  Sigmoid
  StopGrad
  Add
  Sub
  Mul
  Div
  Pow(Double)
  Select
  Reshape(Array[Int32])
  Transpose(Array[Int32])
  Broadcast(Array[Int32])
  Sum(Int32?)
  Mean(Int32?)
  MatMul
  Cast(DType)
  Slice(start~ : Int32, end~ : Int32, axis~ : Int32)
  Concat(axis~ : Int32)
  Pad(before~ : Int32, after~ : Int32, axis~ : Int32, value~ : Double)
  Gather(indices~ : Array[Int32], axis~ : Int32)
  ScatterAdd(indices~ : Array[Int32], axis~ : Int32, target_dim~ : Int32)
  Conv1d(stride~ : Int32, padding~ : Int32, dilation~ : Int32, groups~ : Int32)
  Conv2d(
    stride_h~ : Int32,
    stride_w~ : Int32,
    pad_h~ : Int32,
    pad_w~ : Int32,
    dil_h~ : Int32,
    dil_w~ : Int32,
    groups~ : Int32,
  )
  ReduceWindow(
    kind~ : WindowKind,
    window~ : Int32,
    stride~ : Int32,
    padding~ : Int32,
  )
  Einsum(spec~ : String)
  LogSumExp(axis~ : Int32?)
  LogSumExpPair
  Softplus
  Log1p
  Expm1
  Cholesky
  SolveTriangular(lower~ : Bool, trans~ : Bool)
  SvdValues
  Rfft
  Irfft(n~ : Int32)
  CustomVjp(id~ : Int32)
  CustomJvp(id~ : Int32)
  Custom(String)
}

///|
/// Reduction modes for sliding-window operators.
#derive(Eq, @debug.Debug)
pub(all) enum WindowKind {
  Max
  Avg
  Sum
}

///|
/// Registered closure pair implementing a custom reverse-mode VJP rule.
pub struct CustomVjpEntry {
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused
}

///|
/// Registered closure pair implementing a custom forward-mode JVP rule.
pub struct CustomJvpEntry {
  fwd : (Array[Tensor]) -> Tensor raise Refused
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused
}

///|
let custom_vjp_entries : Array[CustomVjpEntry] = []

///|
let custom_jvp_entries : Array[CustomJvpEntry] = []

///|
/// Looks up a registered `custom_vjp` rule by numeric identifier.
pub fn lookup_custom_vjp(id : Int32) -> CustomVjpEntry raise Refused {
  if id < 0 || id >= custom_vjp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_vjp id \{id}")
  }
  custom_vjp_entries[id]
}

///|
/// Looks up a registered `custom_jvp` rule by numeric identifier.
pub fn lookup_custom_jvp(id : Int32) -> CustomJvpEntry raise Refused {
  if id < 0 || id >= custom_jvp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_jvp id \{id}")
  }
  custom_jvp_entries[id]
}

///|
/// Closure-based custom reverse-mode differentiation rule (composable with `grad`/`vjp`/`Tape`).
pub fn custom_vjp(
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused,
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_vjp_entries.length()
  custom_vjp_entries.push({ fwd, bwd, })
  dispatch_prim(CustomVjp(id~), inputs)
}

///|
/// Closure-based custom forward-mode differentiation rule (composable with `jvp`/`jacfwd`).
pub fn custom_jvp(
  fwd : (Array[Tensor]) -> Tensor raise Refused,
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_jvp_entries.length()
  custom_jvp_entries.push({ fwd, jvp_fn, })
  dispatch_prim(CustomJvp(id~), inputs)
}

///|
/// Open custom primitive differentiation contract (`CustomDiff` extension seam).
pub(open) trait PrimitiveRule {
  fn name(Self) -> String
  fn eval(Self, ArrayView[@moonvec.NDArray]) -> @moonvec.NDArray raise Refused
  fn jvp(Self, ArrayView[Tensor], ArrayView[Tensor]) -> Tensor raise Refused
  fn transpose(Self, Tensor, ArrayView[Tensor?]) -> Array[Tensor?] raise Refused
  fn batch(Self, ArrayView[Tensor], ArrayView[Int32?]) -> (Tensor, Int32?) raise Refused
}

///|
/// Registry mapping custom primitive names to their `PrimitiveRule` handlers.
pub struct PrimitiveRegistry {
  rules : Map[String, &PrimitiveRule]
}

///|
/// Creates an empty `PrimitiveRegistry`.
pub fn PrimitiveRegistry::new() -> PrimitiveRegistry {
  { rules: Map([]), }
}

///|
/// Registers or replaces a `PrimitiveRule` by name.
pub fn PrimitiveRegistry::register(
  self : PrimitiveRegistry,
  rule : &PrimitiveRule,
) -> Unit {
  self.rules[rule.name()] = rule
}

///|
/// Retrieves a registered `PrimitiveRule` by name.
pub fn PrimitiveRegistry::get(
  self : PrimitiveRegistry,
  name : String,
) -> &PrimitiveRule? {
  self.rules.get(name)
}

///|
/// Evaluates extended `PrimOp` variants directly on materialized `NDArray` operands.
pub fn eval_eager_ext(
  op : PrimOp,
  nds : Array[@moonvec.NDArray],
) -> Tensor raise Refused {
  let res : @moonvec.NDArray = match op {
    Cast(dt) =>
      @moonvec.astype(nds[0], dtype=dt.to_vec()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Slice(start~, end~, axis~) => eval_slice(nds[0], start, end, axis)
    Concat(axis~) =>
      @moonvec.concatenate(nds, axis~) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Pad(before~, after~, axis~, value~) =>
      eval_pad(nds[0], before, after, axis, value)
    Gather(indices~, axis~) => eval_gather(nds[0], indices, axis)
    ScatterAdd(indices~, axis~, target_dim~) =>
      eval_scatter_add(nds[0], nds[1], indices, axis, target_dim)
    Conv1d(stride~, padding~, dilation~, groups~) =>
      eval_conv1d(nds[0], nds[1], stride, padding, dilation, groups)
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) =>
      eval_conv2d(
        nds[0],
        nds[1],
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
      )
    ReduceWindow(kind~, window~, stride~, padding~) =>
      eval_reduce_window_1d(nds[0], kind, window, stride, padding)
    Einsum(spec~) =>
      @moonvec.einsum(spec[:], nds) catch {
        err => raise ShapeMismatch("\{err}")
      }
    LogSumExp(axis~) => eval_logsumexp(nds[0], axis)
    LogSumExpPair => {
      let a = nd_to_doubles(nds[0])
      let b = nd_to_doubles(nds[1])
      let sh = @moonvec.broadcast_shape(nds[0].shape(), nds[1].shape()) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let out = Array::makei(prod(sh), i => {
        stable_logsumexp_pair_f64(a[i % a.length()], b[i % b.length()])
      })
      @moonvec.from_doubles(out, sh, dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Softplus => {
      let d = nd_to_doubles(nds[0]).map(stable_softplus_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Log1p => {
      let d = nd_to_doubles(nds[0]).map(stable_log1p_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Expm1 => {
      let d = nd_to_doubles(nds[0]).map(stable_expm1_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Cholesky =>
      @linalg.cholesky(nds[0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
    SolveTriangular(lower~, trans~) =>
      @linalg.solve_triangular(nds[0], nds[1], lower~, trans~) catch {
        err => raise ShapeMismatch("\{err}")
      }
    SvdValues => {
      let (_, s, _) = @linalg.svd(nds[0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
      s
    }
    Rfft => eval_rfft_nd(nds[0])
    Irfft(n~) => eval_irfft_nd(nds[0], n)
    CustomVjp(id~) => {
      let entry = lookup_custom_vjp(id)
      let ts = nds.map(a => Eager(a))
      return (entry.fwd)(ts).0
    }
    CustomJvp(id~) => {
      let entry = lookup_custom_jvp(id)
      let ts = nds.map(a => Eager(a))
      return (entry.fwd)(ts)
    }
    _ => raise UnsupportedPrimitive("unhandled extended primitive")
  }
  Eager(res)
}

///|
/// Evaluates a primitive eagerly on materialized `Eager` tensors.
pub fn eval_eager(op : PrimOp, args : Array[Tensor]) -> Tensor raise Refused {
  let nds : Array[@moonvec.NDArray] = []
  for a in args {
    nds.push(a.to_ndarray())
  }
  let res : @moonvec.NDArray = match op {
    Neg => -nds[0]
    Exp => @moonvec.exp(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Log => @moonvec.log(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Tanh => @moonvec.tanh(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Sin => @moonvec.sin(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Cos => @moonvec.cos(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Sqrt => @moonvec.sqrt(nds[0]) catch { err => raise ShapeMismatch("\{err}") }
    Abs =>
      @moonvec.absolute(nds[0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Relu =>
      @moonvec.maximum_scalar(nds[0], 0.0) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Sigmoid => {
      let neg_x = -nds[0]
      let ex = @moonvec.exp(neg_x) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let denom = @moonvec.add_scalar(ex, 1.0) catch {
        err => raise ShapeMismatch("\{err}")
      }
      @moonvec.reciprocal(denom) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    StopGrad => nds[0]
    Add => nds[0] + nds[1]
    Sub => nds[0] - nds[1]
    Mul => nds[0] * nds[1]
    Div => nds[0] / nds[1]
    Pow(p) =>
      @moonvec.power_scalar(nds[0], p) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Select =>
      @moonvec.select(nds[0], nds[1], nds[2]) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Reshape(sh) =>
      @moonvec.reshape(nds[0], sh) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Transpose(axes) =>
      @moonvec.transpose(nds[0], axes~) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Broadcast(sh) =>
      @moonvec.broadcast_to(nds[0], sh) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Sum(ax) =>
      match ax {
        Some(a) =>
          @moonvec.sum(nds[0], axis=a) catch {
            err => raise ShapeMismatch("\{err}")
          }
        None =>
          @moonvec.sum(nds[0]) catch {
            err => raise ShapeMismatch("\{err}")
          }
      }
    Mean(ax) =>
      match ax {
        Some(a) =>
          @moonvec.mean(nds[0], axis=a) catch {
            err => raise ShapeMismatch("\{err}")
          }
        None =>
          @moonvec.mean(nds[0]) catch {
            err => raise ShapeMismatch("\{err}")
          }
      }
    MatMul =>
      @moonvec.matmul(nds[0], nds[1]) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Custom(name) =>
      raise UnsupportedPrimitive("no eager rule for custom primitive \{name}")
    other => return eval_eager_ext(other, nds)
  }
  Eager(res)
}

///|
/// Dispatches `op` to the highest active `TraceHandler`, symbolic shape evaluator, or eager evaluator.
pub fn dispatch_prim(op : PrimOp, args : Array[Tensor]) -> Tensor raise Refused {
  let lv = max_trace_level(args)
  if lv > 0 {
    match find_handler(lv) {
      Some(h) => return h.apply_prim(op, args)
      None => raise TraceEscape("no active trace handler for level \{lv}")
    }
  }
  let mut any_sym = false
  for a in args {
    match a {
      Symbolic(_) => any_sym = true
      _ => ()
    }
  }
  if any_sym {
    return Symbolic(infer_aval(op, args))
  }
  eval_eager(op, args)
}

///|
fn unsafe_dispatch(op : PrimOp, args : Array[Tensor]) -> Tensor {
  dispatch_prim(op, args) catch {
    err => abort("tensor op failed: \{err}")
  }
}
