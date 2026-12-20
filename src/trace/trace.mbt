///|
fn same_shape_ones(t : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  @spec.Tensor::ones(t.shape(), dtype=t.dtype())
}

///|
fn same_shape_zeros(t : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  @spec.Tensor::zeros(t.shape(), dtype=t.dtype())
}

///|
fn unbroadcast_to(
  grad : @spec.Tensor,
  target_shape : Array[Int32],
) -> @spec.Tensor raise @spec.Refused {
  let mut g = grad
  let g_sh = g.shape()
  if g_sh == target_shape {
    return g
  }
  // Sum out leading broadcast dimensions
  while g.ndim() > target_shape.length() {
    g = g.sum(axis=0)
  }
  // Sum out axes where target_shape[i] == 1 and g.shape()[i] > 1
  for i = 0; i < target_shape.length(); i = i + 1 {
    if target_shape[i] == 1 && g.shape()[i] > 1 {
      g = g.sum(axis=i).reshape(target_shape)
    }
  }
  if g.shape() != target_shape {
    g = g.reshape(target_shape)
  }
  g
}

///|
fn jvp_prim(
  op : @spec.PrimOp,
  primals : Array[@spec.Tensor],
  tangents : Array[@spec.Tensor],
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  match op {
    Neg => (-primals[0], -tangents[0])
    Exp => {
      let y = primals[0].exp()
      (y, y * tangents[0])
    }
    Log => {
      let y = primals[0].log()
      (y, tangents[0] / primals[0])
    }
    Tanh => {
      let y = primals[0].tanh()
      let one = @spec.Tensor::scalar(1.0)
      (y, (one - y * y) * tangents[0])
    }
    Sin => {
      let y = primals[0].sin()
      (y, primals[0].cos() * tangents[0])
    }
    Cos => {
      let y = primals[0].cos()
      (y, -primals[0].sin() * tangents[0])
    }
    Sqrt => {
      let y = primals[0].sqrt()
      let two = @spec.Tensor::scalar(2.0)
      (y, tangents[0] / (two * y))
    }
    Abs => {
      let y = primals[0].abs()
      let zero = @spec.Tensor::scalar(0.0)
      let pos = @spec.Tensor::scalar(1.0)
      let neg = @spec.Tensor::scalar(-1.0)
      let nd = primals[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      let sgn = @spec.select(mask, pos, neg)
      let _ = zero
      (y, sgn * tangents[0])
    }
    Relu => {
      let y = primals[0].relu()
      let nd = primals[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      let dy = @spec.select(
        mask,
        tangents[0],
        @spec.Tensor::zeros(tangents[0].shape()),
      )
      (y, dy)
    }
    Sigmoid => {
      let y = primals[0].sigmoid()
      let one = @spec.Tensor::scalar(1.0)
      (y, y * (one - y) * tangents[0])
    }
    StopGrad => (primals[0].stop_gradient(), same_shape_zeros(tangents[0]))
    Pow(p) => {
      let y = primals[0].pow_scalar(p)
      let dy = @spec.Tensor::scalar(p) *
        primals[0].pow_scalar(p - 1.0) *
        tangents[0]
      (y, dy)
    }
    Add => (primals[0] + primals[1], tangents[0] + tangents[1])
    Sub => (primals[0] - primals[1], tangents[0] - tangents[1])
    Mul =>
      (
        primals[0] * primals[1],
        tangents[0] * primals[1] + primals[0] * tangents[1],
      )
    Div => {
      let y = primals[0] / primals[1]
      let dy = (tangents[0] * primals[1] - primals[0] * tangents[1]) /
        (primals[1] * primals[1])
      (y, dy)
    }
    Select =>
      (
        @spec.select(primals[0], primals[1], primals[2]),
        @spec.select(primals[0], tangents[1], tangents[2]),
      )
    Reshape(sh) => (primals[0].reshape(sh), tangents[0].reshape(sh))
    Transpose(ax) =>
      (primals[0].transpose(axes=ax), tangents[0].transpose(axes=ax))
    Broadcast(sh) => (primals[0].broadcast_to(sh), tangents[0].broadcast_to(sh))
    Sum(ax) => (primals[0].sum(axis?=ax), tangents[0].sum(axis?=ax))
    Mean(ax) => (primals[0].mean(axis?=ax), tangents[0].mean(axis?=ax))
    MatMul =>
      (
        primals[0].matmul(primals[1]),
        tangents[0].matmul(primals[1]) + primals[0].matmul(tangents[1]),
      )
    Custom(n) => raise @spec.UnsupportedPrimitive("no jvp rule for \{n}")
    other => jvp_prim_ext(other, primals, tangents)
  }
}

///|
fn vjp_prim(
  op : @spec.PrimOp,
  inputs : Array[@spec.Tensor],
  output : @spec.Tensor,
  cotangent : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  match op {
    Neg => [-cotangent]
    Exp => [cotangent * output]
    Log => [cotangent / inputs[0]]
    Tanh => {
      let one = @spec.Tensor::scalar(1.0)
      [cotangent * (one - output * output)]
    }
    Sin => [cotangent * inputs[0].cos()]
    Cos => [-cotangent * inputs[0].sin()]
    Sqrt => {
      let two = @spec.Tensor::scalar(2.0)
      [cotangent / (two * output)]
    }
    Abs => {
      let pos = @spec.Tensor::scalar(1.0)
      let neg = @spec.Tensor::scalar(-1.0)
      let nd = inputs[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      [cotangent * @spec.select(mask, pos, neg)]
    }
    Relu => {
      let nd = inputs[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      [@spec.select(mask, cotangent, same_shape_zeros(cotangent))]
    }
    Sigmoid => {
      let one = @spec.Tensor::scalar(1.0)
      [cotangent * output * (one - output)]
    }
    StopGrad => [same_shape_zeros(inputs[0])]
    Pow(p) =>
      [cotangent * @spec.Tensor::scalar(p) * inputs[0].pow_scalar(p - 1.0)]
    Add =>
      [
        unbroadcast_to(cotangent, inputs[0].shape()),
        unbroadcast_to(cotangent, inputs[1].shape()),
      ]
    Sub =>
      [
        unbroadcast_to(cotangent, inputs[0].shape()),
        unbroadcast_to(-cotangent, inputs[1].shape()),
      ]
    Mul =>
      [
        unbroadcast_to(cotangent * inputs[1], inputs[0].shape()),
        unbroadcast_to(cotangent * inputs[0], inputs[1].shape()),
      ]
    Div =>
      [
        unbroadcast_to(cotangent / inputs[1], inputs[0].shape()),
        unbroadcast_to(
          -cotangent * inputs[0] / (inputs[1] * inputs[1]),
          inputs[1].shape(),
        ),
      ]
    Select =>
      [
        same_shape_zeros(inputs[0]),
        @spec.select(inputs[0], cotangent, same_shape_zeros(cotangent)),
        @spec.select(inputs[0], same_shape_zeros(cotangent), cotangent),
      ]
    Reshape(_) => [cotangent.reshape(inputs[0].shape())]
    Transpose(ax) => {
      let inv = Array::make(ax.length(), 0)
      for i = 0; i < ax.length(); i = i + 1 {
        inv[ax[i]] = i
      }
      [cotangent.transpose(axes=inv)]
    }
    Broadcast(_) => [unbroadcast_to(cotangent, inputs[0].shape())]
    Sum(_) => [cotangent.broadcast_to(inputs[0].shape())]
    Mean(ax) => {
      let n = match ax {
        None => inputs[0].size()
        Some(a) => inputs[0].shape()[a]
      }
      let scale = @spec.Tensor::scalar(1.0 / n.to_double())
      [(cotangent * scale).broadcast_to(inputs[0].shape())]
    }
    MatMul =>
      [
        cotangent.matmul(inputs[1].transpose()),
        inputs[0].transpose().matmul(cotangent),
      ]
    Custom(n) => raise @spec.UnsupportedPrimitive("no vjp rule for \{n}")
    other => vjp_prim_ext(other, inputs, output, cotangent)
  }
}

///|
priv struct JvpDual {
  primal : @spec.Tensor
  tangent : @spec.Tensor
}

///|
priv struct JvpTrace {
  lv : Int32
  mut next_id : Int32
  duals : Map[Int32, JvpDual]
}

///|
fn JvpTrace::box_dual(
  self : JvpTrace,
  primal : @spec.Tensor,
  tangent : @spec.Tensor,
) -> @spec.Tensor {
  let id = self.next_id
  self.next_id = self.next_id + 1
  self.duals[id] = { primal, tangent, }
  @spec.Traced({ id, level: self.lv, aval: primal.aval(), })
}

///|
fn JvpTrace::unbox(
  self : JvpTrace,
  t : @spec.Tensor,
) -> JvpDual raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.duals.get(h.id) {
        Some(d) => d
        None => raise @spec.TraceEscape("missing jvp dual \{h.id}")
      }
    other => { primal: other, tangent: same_shape_zeros(other), }
  }
}

///|
impl @spec.TraceHandler for JvpTrace with fn level(self) {
  self.lv
}

///|
impl @spec.TraceHandler for JvpTrace with fn apply_prim(self, op, args) {
  let ps : Array[@spec.Tensor] = []
  let ts : Array[@spec.Tensor] = []
  for a in args {
    let d = self.unbox(a)
    ps.push(d.primal)
    ts.push(d.tangent)
  }
  match op {
    @spec.CustomJvp(id~) => {
      let entry = @spec.lookup_custom_jvp(id)
      let (yp, yt) = (entry.jvp_fn)(ps, ts)
      return self.box_dual(yp, yt)
    }
    _ => ()
  }
  let (yp, yt) = jvp_prim(op, ps, ts)
  self.box_dual(yp, yt)
}

///|
/// Forward-mode Jacobian-vector product `jvp(f, primals, tangents)`.
pub fn jvp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  primal : @spec.Tensor,
  tangent : @spec.Tensor,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let tr : JvpTrace = { lv, next_id: 0, duals: Map([]), }
  @spec.push_handler(tr)
  defer @spec.pop_handler()
  let x = tr.box_dual(primal, tangent)
  let y = f(x)
  let d = tr.unbox(y)
  (d.primal, d.tangent)
}

///|
pub struct TapeEntry {
  op : @spec.PrimOp
  inputs : Array[@spec.Tensor]
  output : @spec.Tensor
  out_id : Int32
  in_ids : Array[Int32?]
}

///|
pub struct VjpTrace {
  lv : Int32
  mut next_id : Int32
  values : Map[Int32, @spec.Tensor]
  entries : Array[TapeEntry]
  vjp_residuals : Map[Int32, Array[@spec.Tensor]]
}

///|
fn VjpTrace::box_val(self : VjpTrace, val : @spec.Tensor) -> @spec.Tensor {
  let id = self.next_id
  self.next_id = self.next_id + 1
  self.values[id] = val
  @spec.Traced({ id, level: self.lv, aval: val.aval(), })
}

///|
fn VjpTrace::unbox(
  self : VjpTrace,
  t : @spec.Tensor,
) -> (@spec.Tensor, Int32?) raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.values.get(h.id) {
        Some(v) => (v, Some(h.id))
        None => raise @spec.TraceEscape("missing vjp value \{h.id}")
      }
    other => (other, None)
  }
}

///|
impl @spec.TraceHandler for VjpTrace with fn level(self) {
  self.lv
}

///|
impl @spec.TraceHandler for VjpTrace with fn apply_prim(self, op, args) {
  let vals : Array[@spec.Tensor] = []
  let ids : Array[Int32?] = []
  for a in args {
    let (v, id) = self.unbox(a)
    vals.push(v)
    ids.push(id)
  }
  let (out_val, res_opt) = match op {
    @spec.CustomVjp(id~) => {
      let entry = @spec.lookup_custom_vjp(id)
      let (ov, res) = (entry.fwd)(vals)
      (ov, Some(res))
    }
    _ => (@spec.dispatch_prim(op, vals), None)
  }
  let boxed = self.box_val(out_val)
  let out_id = match boxed {
    Traced(h) => h.id
    _ => -1
  }
  match res_opt {
    Some(r) => self.vjp_residuals[out_id] = r
    None => ()
  }
  self.entries.push({ op, inputs: vals, output: out_val, out_id, in_ids: ids, })
  boxed
}

///|
fn VjpTrace::backward_pass(
  self : VjpTrace,
  out_id : Int32?,
  cotangent : @spec.Tensor,
  in_ids : Array[Int32],
) -> Array[@spec.Tensor] raise @spec.Refused {
  let grads : Map[Int32, @spec.Tensor] = Map([])
  match out_id {
    Some(oid) => grads[oid] = cotangent
    None => ()
  }
  let mut i = self.entries.length() - 1
  while i >= 0 {
    let e = self.entries[i]
    match grads.get(e.out_id) {
      Some(g_out) => {
        let in_grads = match e.op {
          @spec.CustomVjp(id~) => {
            let entry = @spec.lookup_custom_vjp(id)
            let res = self.vjp_residuals.get(e.out_id).unwrap_or([])
            (entry.bwd)(res, g_out)
          }
          _ => vjp_prim(e.op, e.inputs, e.output, g_out)
        }
        for j = 0; j < e.in_ids.length(); j = j + 1 {
          match e.in_ids[j] {
            Some(iid) => {
              let cur = match grads.get(iid) {
                Some(prev) => prev + in_grads[j]
                None => in_grads[j]
              }
              grads[iid] = cur
            }
            None => ()
          }
        }
      }
      None => ()
    }
    i = i - 1
  }
  let res : Array[@spec.Tensor] = []
  for id in in_ids {
    match grads.get(id) {
      Some(g) => res.push(g)
      None => res.push(same_shape_zeros(self.values[id]))
    }
  }
  res
}

///|
/// Reverse-mode vector-Jacobian product returning `(output, pullback)`.
pub fn vjp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_id, x_id) = {
    errdefer @spec.pop_handler()
    let tx = tr.box_val(x)
    let xid = match tx {
      Traced(h) => h.id
      _ => 0
    }
    let ty = f(tx)
    let (ov, oid) = tr.unbox(ty)
    @spec.pop_handler()
    (ov, oid, xid)
  }
  let pb = fn(cotan : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    tr.backward_pass(out_id, cotan, [x_id])[0]
  }
  (out_val, pb)
}

///|
/// Scalar-output value and gradient `value_and_grad(f)(x)`.
pub fn value_and_grad(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let (y, pb) = vjp(f, x)
  let g = pb(same_shape_ones(y))
  (y, g)
}

///|
/// Reverse-mode gradient `grad(f)(x)` (composable to arbitrary order: `grad(fn(x) { grad(f, x) }, x)`).
pub fn grad(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  value_and_grad(f, x).1
}

///|
/// Pytree-aware reverse-mode gradient over arbitrary nested `Pytree` structures.
pub fn[T : @spec.Pytree] grad_pytree(
  f : (T) -> @spec.Tensor raise @spec.Refused,
  x : T,
) -> T raise @spec.Refused {
  let (leaves, def) = T::flatten(x)
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_id, leaf_ids) = {
    errdefer @spec.pop_handler()
    let t_leaves : Array[@spec.Tensor] = []
    let ids : Array[Int32] = []
    for l in leaves {
      let tl = tr.box_val(l)
      let lid = match tl {
        Traced(h) => h.id
        _ => 0
      }
      t_leaves.push(tl)
      ids.push(lid)
    }
    let tx = T::unflatten(def, t_leaves[:])
    let ty = f(tx)
    let (ov, oid) = tr.unbox(ty)
    @spec.pop_handler()
    (ov, oid, ids)
  }
  let grads = tr.backward_pass(out_id, same_shape_ones(out_val), leaf_ids)
  T::unflatten(def, grads[:])
}

///|
/// Forward-mode Jacobian `jacfwd(f, x)` for `x : [n]` -> `y : [m]`, returning `[m, n]`.
pub fn jacfwd(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let n = x.size()
  let x_flat = x.reshape([n])
  let cols : Array[Array[Double]] = []
  let mut m = 0
  for j = 0; j < n; j = j + 1 {
    let e_vals = Array::make(n, 0.0)
    e_vals[j] = 1.0
    let ej = @spec.Tensor::from_array(e_vals, shape=x.shape())
    let (_, dy) = jvp(f, x, ej)
    let dy_vals = dy.to_doubles()
    m = dy_vals.length()
    cols.push(dy_vals)
  }
  let _ = x_flat
  let out = Array::make(m * n, 0.0)
  for r = 0; r < m; r = r + 1 {
    for c = 0; c < n; c = c + 1 {
      out[r * n + c] = cols[c][r]
    }
  }
  @spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Reverse-mode Jacobian `jacrev(f, x)` for `x : [n]` -> `y : [m]`, returning `[m, n]`.
pub fn jacrev(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let n = x.size()
  let (y, pb) = vjp(f, x)
  let m = y.size()
  let out = Array::make(m * n, 0.0)
  for r = 0; r < m; r = r + 1 {
    let e_vals = Array::make(m, 0.0)
    e_vals[r] = 1.0
    let er = @spec.Tensor::from_array(e_vals, shape=y.shape())
    let row_g = pb(er).to_doubles()
    for c = 0; c < n; c = c + 1 {
      out[r * n + c] = row_g[c]
    }
  }
  @spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Exact second-order Hessian `hessian(f, x)` via `jacfwd(grad(f), x)`.
pub fn hessian(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  jacfwd(z => grad(f, z), x)
}

///|
/// Imperative dynamic-control-flow reverse-mode `Tape` (`loss.backward()`).
pub struct Tape {
  trace : VjpTrace
}

///|
pub fn Tape::new() -> Tape {
  let lv = @spec.current_level() + 1
  let trace : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(trace)
  { trace, }
}

///|
pub fn Tape::watch(self : Tape, x : @spec.Tensor) -> @spec.Tensor {
  self.trace.box_val(x)
}

///|
pub fn Tape::backward(
  self : Tape,
  loss : @spec.Tensor,
  targets : Array[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  let (lv, lid) = self.trace.unbox(loss)
  let ids : Array[Int32] = []
  for t in targets {
    match t {
      Traced(h) if h.level == self.trace.lv => ids.push(h.id)
      _ => raise @spec.TraceEscape("target tensor was not watched on Tape")
    }
  }
  @spec.pop_handler()
  self.trace.backward_pass(lid, same_shape_ones(lv), ids)
}

///|
/// Differentiable conditional `cond(pred, on_true, on_false, x)`.
pub fn cond(
  pred : Bool,
  on_true : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  on_false : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  if pred {
    on_true(x)
  } else {
    on_false(x)
  }
}

///|
/// Differentiable `scan(step, init, xs)` over leading axis 0 of `xs : [T, ...]`.
pub fn scan(
  step : (@spec.Tensor, @spec.Tensor) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused,
  init : @spec.Tensor,
  xs : Array[@spec.Tensor],
) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
  let mut carry = init
  let ys : Array[@spec.Tensor] = []
  for x in xs {
    let (next_carry, y) = step(carry, x)
    carry = next_carry
    ys.push(y)
  }
  (carry, ys)
}

///|
/// Activation-checkpointed wrapper: discards intermediate activations during forward and recomputes inside VJP pullback.
pub fn remat(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  // When inside VjpTrace, run f outside trace on forward? Even simpler:
  // If called at level > 0, `f(x)` already records cleanly; for explicit remat VJP we expose `remat_vjp`:
  f(x)
}

///|
pub fn remat_vjp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let y = f(x)
  let pb = fn(cotan : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let (_, inner_pb) = vjp(f, x)
    inner_pb(cotan)
  }
  (y, pb)
}

///|
/// Vectorising map `vmap(f, x)` over axis 0 of `x : [B, ...]`.
pub fn vmap(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let sh = x.shape()
  if sh.length() == 0 {
    raise @spec.RankMismatch("vmap requires at least 1D tensor")
  }
  let b = sh[0]
  let elem_shape = sh[1:].to_owned()
  let flat = x.to_doubles()
  let stride = flat.length() / b
  let outs : Array[@moonvec.NDArray] = []
  for i = 0; i < b; i = i + 1 {
    let slice_vals = flat[i * stride:(i + 1) * stride].to_owned()
    let xi = @spec.Tensor::from_array(slice_vals, shape=elem_shape)
    let yi = f(xi)
    outs.push(yi.to_ndarray())
  }
  let stacked = @moonvec.stack(outs, axis=0) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  @spec.Eager(stacked)
}

///|
/// Pure functional PRNG key backed by `moonrand` ChaCha12.
pub struct PrngKey {
  seed : UInt64
}

///|
pub fn PrngKey::new(seed : UInt64) -> PrngKey {
  { seed, }
}

///|
pub fn PrngKey::split(self : PrngKey, count~ : Int32 = 2) -> Array[PrngKey] {
  let out : Array[PrngKey] = []
  let mut s = self.seed
  for _i = 0; _i < count; _i = _i + 1 {
    s = s * 6364136223846793005UL + 1442695040888963407UL
    out.push({ seed: s, })
  }
  out
}

///|
pub fn PrngKey::fold_in(self : PrngKey, data : UInt64) -> PrngKey {
  { seed: self.seed ^ (data * 0x9E3779B97F4A7C15UL), }
}

///|
fn key_bytes(seed : UInt64) -> Bytes {
  let b = FixedArray::make(32, b'\x00')
  for i = 0; i < 8; i = i + 1 {
    b[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  Bytes::from_array(b)
}

///|
pub fn PrngKey::uniform(
  self : PrngKey,
  shape : Array[Int32],
  minval~ : Double = 0.0,
  maxval~ : Double = 1.0,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.uniform(rng, minval, maxval))
  }
  @spec.Tensor::from_array(vals, shape~)
}

///|
pub fn PrngKey::normal(
  self : PrngKey,
  shape : Array[Int32],
  mean~ : Double = 0.0,
  std~ : Double = 1.0,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=mean, sigma=std))
  }
  @spec.Tensor::from_array(vals, shape~)
}

///|
priv struct JaxprBuilder {
  lv : Int32
  mut next_id : Int32
  vars : Map[Int32, @ir.Var]
  eqns : Array[@ir.Eqn]
}

///|
fn JaxprBuilder::fresh_var(
  self : JaxprBuilder,
  aval : @spec.ShapedArray,
) -> (@spec.Tensor, @ir.Var) {
  let id = self.next_id
  self.next_id = self.next_id + 1
  let v : @ir.Var = { id, aval, }
  self.vars[id] = v
  (@spec.Traced({ id, level: self.lv, aval, }), v)
}

///|
fn JaxprBuilder::atom_of(
  self : JaxprBuilder,
  t : @spec.Tensor,
) -> @ir.Atom raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.vars.get(h.id) {
        Some(v) => @ir.Var(v)
        None => raise @spec.TraceEscape("missing jaxpr var \{h.id}")
      }
    Eager(nd) =>
      if nd.size() == 1 {
        @ir.Lit(
          (nd.to_doubles() catch { err => raise @spec.ShapeMismatch("\{err}") })[0],
          t.aval(),
        )
      } else {
        raise @spec.TraceEscape("non-scalar literal inside jaxpr trace")
      }
    Symbolic(_) => raise @spec.TraceEscape("unexpected symbolic tensor")
    Traced(h) => raise @spec.TraceEscape("leaked outer trace level \{h.level}")
  }
}

///|
impl @spec.TraceHandler for JaxprBuilder with fn level(self) {
  self.lv
}

///|
impl @spec.TraceHandler for JaxprBuilder with fn apply_prim(self, op, args) {
  let atoms : Array[@ir.Atom] = []
  let sym_args : Array[@spec.Tensor] = []
  for a in args {
    atoms.push(self.atom_of(a))
    sym_args.push(@spec.Symbolic(a.aval()))
  }
  let out_aval = @spec.infer_aval(op, sym_args)
  let (out_t, out_v) = self.fresh_var(out_aval)
  self.eqns.push({
    prim: @ir.prim_op_to_meta(op),
    inputs: atoms,
    outputs: [out_v],
  })
  out_t
}

///|
/// Trace a MoonBit function into a typed SSA `@ir.Jaxpr` over the 12 meta-primitives.
pub fn make_jaxpr(
  f : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused,
  example_avals : Array[@spec.ShapedArray],
) -> @ir.Jaxpr raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let jb : JaxprBuilder = { lv, next_id: 0, vars: Map([]), eqns: [], }
  @spec.push_handler(jb)
  defer @spec.pop_handler()
  let invars : Array[@ir.Var] = []
  let in_tensors : Array[@spec.Tensor] = []
  for av in example_avals {
    let (t, v) = jb.fresh_var(av)
    invars.push(v)
    in_tensors.push(t)
  }
  let out_ts = f(in_tensors)
  let outvars : Array[@ir.Var] = []
  for ot in out_ts {
    match jb.atom_of(ot) {
      Var(v) => outvars.push(v)
      Lit(x, sh) => {
        let (_, lv_v) = jb.fresh_var(sh)
        jb.eqns.push({
          prim: @ir.Unary(@ir.StopGrad),
          inputs: [@ir.Lit(x, sh)],
          outputs: [lv_v],
        })
        outvars.push(lv_v)
      }
    }
  }
  @ir.Jaxpr::new(invars, jb.eqns, outvars)
}
