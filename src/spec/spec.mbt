///|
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
#derive(Eq, @debug.Debug)
pub(all) struct ShapedArray {
  shape : Array[Int32]
  dtype : DType
}

///|
pub fn ShapedArray::new(
  shape : Array[Int32],
  dtype~ : DType = F64,
) -> ShapedArray {
  { shape: shape.copy(), dtype, }
}

///|
pub fn ShapedArray::ndim(self : ShapedArray) -> Int32 {
  self.shape.length()
}

///|
pub fn ShapedArray::size(self : ShapedArray) -> Int32 {
  let mut p = 1
  for d in self.shape {
    p = p * d
  }
  p
}

///|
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
#derive(Eq, @debug.Debug)
pub(all) struct TracerHandle {
  id : Int32
  level : Int32
  aval : ShapedArray
}

///|
/// 3-state differentiable Tensor: `Eager` (`moonvec.NDArray`), `Symbolic` (shape-only), or `Traced` (active trace node).
pub(all) enum Tensor {
  Eager(@moonvec.NDArray)
  Symbolic(ShapedArray)
  Traced(TracerHandle)
}

///|
pub fn Tensor::scalar(v : Double) -> Tensor {
  let arr = @moonvec.from_doubles([v], [], dtype=@moonvec.F64) catch {
    _ => abort("unreachable scalar error")
  }
  Eager(arr)
}

///|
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
pub fn Tensor::symbolic(shape : Array[Int32], dtype~ : DType = F64) -> Tensor {
  Symbolic(ShapedArray::new(shape, dtype~))
}

///|
pub fn Tensor::aval(self : Tensor) -> ShapedArray {
  match self {
    Eager(a) => ShapedArray::new(a.shape(), dtype=DType::from_vec(a.dtype()))
    Symbolic(s) => s
    Traced(h) => h.aval
  }
}

///|
pub fn Tensor::shape(self : Tensor) -> Array[Int32] {
  self.aval().shape
}

///|
pub fn Tensor::ndim(self : Tensor) -> Int32 {
  self.shape().length()
}

///|
pub fn Tensor::size(self : Tensor) -> Int32 {
  self.aval().size()
}

///|
pub fn Tensor::dtype(self : Tensor) -> DType {
  self.aval().dtype
}

///|
pub fn Tensor::to_ndarray(self : Tensor) -> @moonvec.NDArray raise Refused {
  match self {
    Eager(a) => a
    Symbolic(_) => raise TraceEscape("cannot materialise Symbolic tensor")
    Traced(_) => raise TraceEscape("cannot materialise Traced tensor")
  }
}

///|
pub fn Tensor::to_doubles(self : Tensor) -> Array[Double] raise Refused {
  let arr = self.to_ndarray()
  arr.to_doubles() catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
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
#derive(Eq, @debug.Debug)
pub(all) enum WindowKind {
  Max
  Avg
  Sum
}

///|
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
pub(open) trait TraceHandler {
  fn level(Self) -> Int32
  fn apply_prim(Self, PrimOp, Array[Tensor]) -> Tensor raise Refused
}

///|
let active_handlers : Array[&TraceHandler] = []

///|
pub fn push_handler(handler : &TraceHandler) -> Unit {
  active_handlers.push(handler)
}

///|
pub fn pop_handler() -> Unit {
  let _ = active_handlers.pop()
}

///|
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

///|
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
pub fn Tensor::exp(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Exp, [self])
}

///|
pub fn Tensor::log(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Log, [self])
}

///|
pub fn Tensor::tanh(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Tanh, [self])
}

///|
pub fn Tensor::sin(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sin, [self])
}

///|
pub fn Tensor::cos(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Cos, [self])
}

///|
pub fn Tensor::sqrt(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sqrt, [self])
}

///|
pub fn Tensor::abs(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Abs, [self])
}

///|
pub fn Tensor::relu(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Relu, [self])
}

///|
pub fn Tensor::sigmoid(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(Sigmoid, [self])
}

///|
pub fn Tensor::pow_scalar(self : Tensor, p : Double) -> Tensor raise Refused {
  dispatch_prim(Pow(p), [self])
}

///|
pub fn Tensor::stop_gradient(self : Tensor) -> Tensor raise Refused {
  dispatch_prim(StopGrad, [self])
}

///|
pub fn Tensor::sum(self : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(Sum(axis), [self])
}

///|
pub fn Tensor::mean(self : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(Mean(axis), [self])
}

///|
pub fn Tensor::matmul(self : Tensor, other : Tensor) -> Tensor raise Refused {
  dispatch_prim(MatMul, [self, other])
}

///|
pub fn Tensor::transpose(
  self : Tensor,
  axes~ : Array[Int32] = [],
) -> Tensor raise Refused {
  let ax = if axes.length() == 0 && self.ndim() == 2 { [1, 0] } else { axes }
  dispatch_prim(Transpose(ax), [self])
}

///|
pub fn Tensor::reshape(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise Refused {
  dispatch_prim(Reshape(shape), [self])
}

///|
pub fn Tensor::broadcast_to(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise Refused {
  dispatch_prim(Broadcast(shape), [self])
}

///|
pub fn select(
  cond : Tensor,
  on_true : Tensor,
  on_false : Tensor,
) -> Tensor raise Refused {
  dispatch_prim(Select, [cond, on_true, on_false])
}

///|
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
pub fn[T : Pytree] tree_flatten(x : T) -> (Array[Tensor], TreeDef) {
  T::flatten(x)
}

///|
pub fn[T : Pytree] tree_unflatten(
  def : TreeDef,
  leaves : ArrayView[Tensor],
) -> T raise Refused {
  T::unflatten(def, leaves)
}

///|
pub fn[T : Pytree] tree_leaves(x : T) -> Array[Tensor] {
  T::flatten(x).0
}

///|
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
pub struct PrimitiveRegistry {
  rules : Map[String, &PrimitiveRule]
}

///|
pub fn PrimitiveRegistry::new() -> PrimitiveRegistry {
  { rules: Map([]), }
}

///|
pub fn PrimitiveRegistry::register(
  self : PrimitiveRegistry,
  rule : &PrimitiveRule,
) -> Unit {
  self.rules[rule.name()] = rule
}

///|
pub fn PrimitiveRegistry::get(
  self : PrimitiveRegistry,
  name : String,
) -> &PrimitiveRule? {
  self.rules.get(name)
}
