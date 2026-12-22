// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
  while g.ndim() > target_shape.length() {
    g = g.sum(axis=0)
  }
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
      let pos = @spec.Tensor::scalar(1.0)
      let neg = @spec.Tensor::scalar(-1.0)
      let nd = primals[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      (y, @spec.select(mask, pos, neg) * tangents[0])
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
/// Forward linearization returning `(primal_out, tangent_fn)` (`jax.linearize`).
pub fn linearize(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  primal : @spec.Tensor,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let (y, _) = jvp(f, primal, same_shape_zeros(primal))
  let jvp_fn = fn(t : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    jvp(f, primal, t).1
  }
  (y, jvp_fn)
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
/// Single-pass value, auxiliary payload, and gradient (`jax.value_and_grad(has_aux=True)`).
pub fn[A] value_and_grad_aux(
  f : (@spec.Tensor) -> (@spec.Tensor, A) raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, A, @spec.Tensor) raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, aux, out_id, x_id) = {
    errdefer @spec.pop_handler()
    let tx = tr.box_val(x)
    let xid = match tx {
      Traced(h) => h.id
      _ => 0
    }
    let (ty, aux_val) = f(tx)
    let (ov, oid) = tr.unbox(ty)
    @spec.pop_handler()
    (ov, aux_val, oid, xid)
  }
  let g = tr.backward_pass(out_id, same_shape_ones(out_val), [x_id])[0]
  (out_val, aux, g)
}

///|
/// Reverse-mode gradient `grad(f)(x)`.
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
/// Flax NNX stateful `value_and_grad` over `(path, VarRef[Tensor])` graphs.
/// Differentiates only slots matched by `wrt` (default `Tag("param")`),
/// returning `(loss, grad_state)` while keeping non-differentiated state synchronized in place.
pub fn value_and_grad_state(
  f : (Array[(String, @tree.VarRef[@spec.Tensor])]) -> @spec.Tensor raise @spec.Refused,
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> (@spec.Tensor, @tree.GraphState) raise @spec.Refused {
  let (def, state) = @tree.split(refs)
  let (diff_slots, _) = @tree.filter_state(def, state, wrt)
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_id, diff_ids, updated_refs) = {
    errdefer @spec.pop_handler()
    let t_vals = state.values.copy()
    let dids : Array[Int32] = []
    for slot in diff_slots {
      let tl = tr.box_val(state.values[slot])
      let lid = match tl {
        Traced(h) => h.id
        _ => 0
      }
      t_vals[slot] = tl
      dids.push(lid)
    }
    let t_state : @tree.GraphState = {
      ids: state.ids,
      tags: state.tags,
      values: t_vals,
    }
    let t_refs = @tree.merge(def, t_state)
    let ty = f(t_refs)
    let (ov, oid) = tr.unbox(ty)
    @spec.pop_handler()
    (ov, oid, dids, t_refs)
  }
  // Propagate non-differentiated state updates back to original VarRefs.
  let (_, post_state) = @tree.split(updated_refs)
  let clean_vals = state.values.copy()
  for i = 0; i < clean_vals.length(); i = i + 1 {
    if !diff_slots.contains(i) {
      clean_vals[i] = post_state.values[i]
    }
  }
  @tree.update(refs, { ids: state.ids, tags: state.tags, values: clean_vals, })
  let dgrads = tr.backward_pass(out_id, same_shape_ones(out_val), diff_ids)
  let g_vals : Array[@spec.Tensor] = []
  let g_ids : Array[Int32] = []
  let g_tags : Array[String] = []
  for i = 0; i < diff_slots.length(); i = i + 1 {
    let slot = diff_slots[i]
    g_ids.push(state.ids[slot])
    g_tags.push(state.tags[slot])
    g_vals.push(dgrads[i])
  }
  (out_val, { ids: g_ids, tags: g_tags, values: g_vals, })
}

///|
/// Flax NNX stateful `grad` over `(path, VarRef[Tensor])` graphs.
pub fn grad_state(
  f : (Array[(String, @tree.VarRef[@spec.Tensor])]) -> @spec.Tensor raise @spec.Refused,
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> @tree.GraphState raise @spec.Refused {
  value_and_grad_state(f, refs, wrt~).1
}

///|
/// Forward-mode Jacobian `jacfwd(f, x)` for `x : [n]` -> `y : [m]`, returning `[m, n]`.
pub fn jacfwd(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let n = x.size()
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
/// Matrix-free Hessian-vector product `H(f)(x) @ v` via forward-over-reverse (`O(N)` memory).
pub fn hvp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  v : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  jvp(z => grad(f, z), x, v).1
}

///|
fn binom(n : Int32, k : Int32) -> Double {
  if k < 0 || k > n {
    return 0.0
  }
  let mut r = 1.0
  let kk = if k < n - k { k } else { n - k }
  for i = 0; i < kk; i = i + 1 {
    r = r * (n - i).to_double() / (i + 1).to_double()
  }
  r
}

///|
priv struct JetTrace {
  lv : Int32
  order : Int32
  mut next_id : Int32
  jets : Map[Int32, Array[@spec.Tensor]]
}

///|
fn JetTrace::box_jet(
  self : JetTrace,
  coeffs : Array[@spec.Tensor],
) -> @spec.Tensor {
  let id = self.next_id
  self.next_id = self.next_id + 1
  self.jets[id] = coeffs
  @spec.Traced({ id, level: self.lv, aval: coeffs[0].aval(), })
}

///|
fn JetTrace::unbox(
  self : JetTrace,
  t : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.jets.get(h.id) {
        Some(cs) => cs
        None => raise @spec.TraceEscape("missing jet node \{h.id}")
      }
    other => {
      let cs : Array[@spec.Tensor] = [other]
      for _m = 1; _m <= self.order; _m = _m + 1 {
        cs.push(same_shape_zeros(other))
      }
      cs
    }
  }
}

///|
impl @spec.TraceHandler for JetTrace with fn level(self) {
  self.lv
}

///|
fn jet_prim(
  op : @spec.PrimOp,
  args : Array[Array[@spec.Tensor]],
  order : Int32,
) -> Array[@spec.Tensor] raise @spec.Refused {
  let k = order
  let out : Array[@spec.Tensor] = []
  match op {
    Add =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m] + args[1][m])
      }
    Sub =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m] - args[1][m])
      }
    Neg =>
      for m = 0; m <= k; m = m + 1 {
        out.push(-args[0][m])
      }
    Mul =>
      for m = 0; m <= k; m = m + 1 {
        let mut acc = args[0][0] * args[1][m]
        for j = 1; j <= m; j = j + 1 {
          acc = acc +
            @spec.Tensor::scalar(binom(m, j)) * args[0][j] * args[1][m - j]
        }
        out.push(acc)
      }
    Div =>
      for m = 0; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j <= m; j = j + 1 {
          acc = acc -
            @spec.Tensor::scalar(binom(m, j)) * args[1][j] * out[m - j]
        }
        out.push(acc / args[1][0])
      }
    Exp => {
      out.push(args[0][0].exp())
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][1] * out[m - 1]
        for j = 2; j <= m; j = j + 1 {
          acc = acc +
            @spec.Tensor::scalar(binom(m - 1, j - 1)) * args[0][j] * out[m - j]
        }
        out.push(acc)
      }
    }
    Log => {
      out.push(args[0][0].log())
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j < m; j = j + 1 {
          acc = acc -
            @spec.Tensor::scalar(binom(m - 1, j - 1)) * args[0][j] * out[m - j]
        }
        out.push(acc / args[0][0])
      }
    }
    Sin | Cos => {
      let s : Array[@spec.Tensor] = [args[0][0].sin()]
      let c : Array[@spec.Tensor] = [args[0][0].cos()]
      for m = 1; m <= k; m = m + 1 {
        let mut ds = args[0][1] * c[m - 1]
        let mut dc = -(args[0][1] * s[m - 1])
        for j = 2; j <= m; j = j + 1 {
          let coef = @spec.Tensor::scalar(binom(m - 1, j - 1))
          ds = ds + coef * args[0][j] * c[m - j]
          dc = dc - coef * args[0][j] * s[m - j]
        }
        s.push(ds)
        c.push(dc)
      }
      return match op {
        Sin => s
        _ => c
      }
    }
    Sqrt => {
      let y0 = args[0][0].sqrt()
      out.push(y0)
      let two_y0 = @spec.Tensor::scalar(2.0) * y0
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j < m; j = j + 1 {
          acc = acc - @spec.Tensor::scalar(binom(m, j)) * out[j] * out[m - j]
        }
        out.push(acc / two_y0)
      }
    }
    Pow(p) => {
      let a0 = args[0][0]
      let y0 = a0.pow_scalar(p)
      out.push(y0)
      for m = 1; m <= k; m = m + 1 {
        let mut lhs = @spec.Tensor::scalar(p) * args[0][1] * out[m - 1]
        for j = 2; j <= m; j = j + 1 {
          lhs = lhs +
            @spec.Tensor::scalar(p * binom(m - 1, j - 1)) *
            args[0][j] *
            out[m - j]
        }
        for j = 1; j < m; j = j + 1 {
          lhs = lhs -
            @spec.Tensor::scalar(binom(m - 1, j)) * args[0][j] * out[m - j]
        }
        out.push(lhs / a0)
      }
    }
    Sum(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].sum(axis?=ax))
      }
    Mean(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].mean(axis?=ax))
      }
    Reshape(sh) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].reshape(sh))
      }
    Transpose(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].transpose(axes=ax))
      }
    Broadcast(sh) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].broadcast_to(sh))
      }
    _ => raise @spec.UnsupportedPrimitive("jet unsupported primitive")
  }
  out
}

///|
impl @spec.TraceHandler for JetTrace with fn apply_prim(self, op, args) {
  let jargs : Array[Array[@spec.Tensor]] = []
  for a in args {
    jargs.push(self.unbox(a))
  }
  self.box_jet(jet_prim(op, jargs, self.order))
}

///|
/// Higher-order truncated Taylor series forward differentiation (`jax.experimental.jet`).
/// Propagates `[primal, d1, d2, ..., dk]` in `O(k^2)` ops instead of `O(2^k)` nested `jvp`.
/// Returns `(primal_out, [d1_out, d2_out, ..., dk_out])`.
pub fn jet(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  primal : @spec.Tensor,
  series : Array[@spec.Tensor],
) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
  let order = series.length()
  let lv = @spec.current_level() + 1
  let tr : JetTrace = { lv, order, next_id: 0, jets: Map([]), }
  @spec.push_handler(tr)
  defer @spec.pop_handler()
  let coeffs : Array[@spec.Tensor] = [primal]
  for s in series {
    coeffs.push(s)
  }
  let tx = tr.box_jet(coeffs)
  let ty = f(tx)
  let res = tr.unbox(ty)
  (res[0], res[1:].to_owned())
}

///|
fn prod_i32(shape : Array[Int32]) -> Int32 {
  let mut p = 1
  for d in shape {
    p = p * d
  }
  p
}

///|
fn norm_ax(axis : Int32, ndim : Int32) -> Int32 raise @spec.Refused {
  let a = if axis < 0 { axis + ndim } else { axis }
  if a < 0 || a >= ndim {
    raise @spec.InvalidAxis("axis \{axis} out of range")
  }
  a
}

///|
fn keep_dim_shape(shape : Array[Int32], axis : Int32?) -> Array[Int32] {
  match axis {
    None => Array::make(shape.length(), 1)
    Some(a) => {
      let ax = if a < 0 { a + shape.length() } else { a }
      let out = shape.copy()
      out[ax] = 1
      out
    }
  }
}

///|
fn mat_mul_d(
  a : Array[Double],
  m : Int32,
  k : Int32,
  b : Array[Double],
  n : Int32,
) -> Array[Double] {
  let out = Array::make(m * n, 0.0)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut s = 0.0
      for p = 0; p < k; p = p + 1 {
        s = s + a[i * k + p] * b[p * n + j]
      }
      out[i * n + j] = s
    }
  }
  out
}

///|
fn mat_tr_d(a : Array[Double], m : Int32, n : Int32) -> Array[Double] {
  let out = Array::make(n * m, 0.0)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      out[j * m + i] = a[i * n + j]
    }
  }
  out
}

///|
fn phi_tril(a : Array[Double], n : Int32) -> Array[Double] {
  let out = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j <= i; j = j + 1 {
      out[i * n + j] = if i == j { 0.5 * a[i * n + j] } else { a[i * n + j] }
    }
  }
  out
}

///|
fn mask_tri(a : Array[Double], n : Int32, lower : Bool) -> Array[Double] {
  let out = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if (lower && j <= i) || (!lower && j >= i) {
        out[i * n + j] = a[i * n + j]
      }
    }
  }
  out
}

///|
fn solve_tri_nd(
  l_nd : @moonvec.NDArray,
  rhs_nd : @moonvec.NDArray,
  lower : Bool,
  trans : Bool,
) -> @moonvec.NDArray raise @spec.Refused {
  @linalg.solve_triangular(l_nd, rhs_nd, lower~, trans~) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn conv1d_vjp(
  x : @spec.Tensor,
  w : @spec.Tensor,
  g : @spec.Tensor,
  stride : Int32,
  padding : Int32,
  dilation : Int32,
  groups : Int32,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  let gsh = g.shape()
  let (b, c_in, l_in) = (xsh[0], xsh[1], xsh[2])
  let (c_out, c_in_g, k) = (wsh[0], wsh[1], wsh[2])
  let l_out = gsh[2]
  let c_out_g = c_out / groups
  let xd = x.to_doubles()
  let wd = w.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(b * c_in * l_in, 0.0)
  let dw = Array::make(c_out * c_in_g * k, 0.0)
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let grp = oc / c_out_g
      for ol = 0; ol < l_out; ol = ol + 1 {
        let gv = gd[(n * c_out + oc) * l_out + ol]
        for ic = 0; ic < c_in_g; ic = ic + 1 {
          let x_ch = grp * c_in_g + ic
          for ki = 0; ki < k; ki = ki + 1 {
            let il = ol * stride - padding + ki * dilation
            if il >= 0 && il < l_in {
              let x_idx = (n * c_in + x_ch) * l_in + il
              let w_idx = (oc * c_in_g + ic) * k + ki
              dx[x_idx] = dx[x_idx] + gv * wd[w_idx]
              dw[w_idx] = dw[w_idx] + gv * xd[x_idx]
            }
          }
        }
      }
    }
  }
  (
    @spec.Tensor::from_array(dx, shape=xsh),
    @spec.Tensor::from_array(dw, shape=wsh),
  )
}

///|
fn conv2d_vjp(
  x : @spec.Tensor,
  w : @spec.Tensor,
  g : @spec.Tensor,
  sh : Int32,
  sw : Int32,
  ph : Int32,
  pw : Int32,
  dh : Int32,
  dw_dil : Int32,
  groups : Int32,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  let gsh = g.shape()
  let (b, c_in, h_in, w_in) = (xsh[0], xsh[1], xsh[2], xsh[3])
  let (c_out, c_in_g, kh, kw) = (wsh[0], wsh[1], wsh[2], wsh[3])
  let (h_out, w_out) = (gsh[2], gsh[3])
  let c_out_g = c_out / groups
  let xd = x.to_doubles()
  let wd = w.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(b * c_in * h_in * w_in, 0.0)
  let dw = Array::make(c_out * c_in_g * kh * kw, 0.0)
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let grp = oc / c_out_g
      for oh = 0; oh < h_out; oh = oh + 1 {
        for ow = 0; ow < w_out; ow = ow + 1 {
          let gv = gd[((n * c_out + oc) * h_out + oh) * w_out + ow]
          for ic = 0; ic < c_in_g; ic = ic + 1 {
            let x_ch = grp * c_in_g + ic
            for kih = 0; kih < kh; kih = kih + 1 {
              let ih = oh * sh - ph + kih * dh
              if ih >= 0 && ih < h_in {
                for kiw = 0; kiw < kw; kiw = kiw + 1 {
                  let iw = ow * sw - pw + kiw * dw_dil
                  if iw >= 0 && iw < w_in {
                    let x_idx = ((n * c_in + x_ch) * h_in + ih) * w_in + iw
                    let w_idx = ((oc * c_in_g + ic) * kh + kih) * kw + kiw
                    dx[x_idx] = dx[x_idx] + gv * wd[w_idx]
                    dw[w_idx] = dw[w_idx] + gv * xd[x_idx]
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  (
    @spec.Tensor::from_array(dx, shape=xsh),
    @spec.Tensor::from_array(dw, shape=wsh),
  )
}

///|
fn reduce_window_vjp(
  x : @spec.Tensor,
  g : @spec.Tensor,
  kind : @spec.WindowKind,
  window : Int32,
  stride : Int32,
  padding : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let xsh = x.shape()
  let l_in = xsh[xsh.length() - 1]
  let l_out = g.shape()[g.ndim() - 1]
  let outer = prod_i32(xsh) / l_in
  let xd = x.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(outer * l_in, 0.0)
  for o = 0; o < outer; o = o + 1 {
    for ol = 0; ol < l_out; ol = ol + 1 {
      let gv = gd[o * l_out + ol]
      match kind {
        @spec.Sum =>
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in {
              dx[o * l_in + il] = dx[o * l_in + il] + gv
            }
          }
        @spec.Avg => {
          let mut cnt = 0
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in {
              cnt = cnt + 1
            }
          }
          if cnt > 0 {
            let share = gv / cnt.to_double()
            for ki = 0; ki < window; ki = ki + 1 {
              let il = ol * stride - padding + ki
              if il >= 0 && il < l_in {
                dx[o * l_in + il] = dx[o * l_in + il] + share
              }
            }
          }
        }
        @spec.Max => {
          let mut best_v = -1.0e308
          let mut best_il = -1
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in {
              let v = xd[o * l_in + il]
              if v > best_v {
                best_v = v
                best_il = il
              }
            }
          }
          if best_il >= 0 {
            dx[o * l_in + best_il] = dx[o * l_in + best_il] + gv
          }
        }
      }
    }
  }
  @spec.Tensor::from_array(dx, shape=xsh)
}

///|
fn split_einsum_spec(
  spec : String,
) -> (Array[String], String) raise @spec.Refused {
  let parts = spec.split("->").to_array()
  if parts.length() != 2 {
    raise @spec.InvalidArgument(
      "einsum spec must contain explicit '->': \{spec}",
    )
  }
  let lhs = parts[0].split(",").map(fn(s) { s.to_owned() }).to_array()
  let rhs = parts[1].to_owned()
  (lhs, rhs)
}

///|
fn einsum_vjp(
  spec : String,
  inputs : Array[@spec.Tensor],
  cotan : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  let (lhs, rhs) = split_einsum_spec(spec)
  let grads : Array[@spec.Tensor] = []
  for i = 0; i < inputs.length(); i = i + 1 {
    let new_lhs : Array[String] = []
    let new_ins : Array[@spec.Tensor] = []
    for j = 0; j < inputs.length(); j = j + 1 {
      if j != i {
        new_lhs.push(lhs[j])
        new_ins.push(inputs[j])
      }
    }
    if rhs.length() > 0 || new_ins.is_empty() {
      new_lhs.push(rhs)
      new_ins.push(cotan)
    } else {
      // Scalar output: multiply remaining product by cotan
      let adj_spec = new_lhs.join(",") + "->" + lhs[i]
      let g = @spec.einsum(adj_spec, new_ins) * cotan
      grads.push(g)
      continue
    }
    let adj_spec = new_lhs.join(",") + "->" + lhs[i]
    let g_raw = @spec.einsum(adj_spec, new_ins)
    grads.push(g_raw)
  }
  grads
}

///|
fn rfft_vjp(g : @spec.Tensor, n : Int32) -> @spec.Tensor raise @spec.Refused {
  let gd = g.to_doubles()
  let k_len = g.shape()[0]
  let pi2 = 2.0 * @math.PI / n.to_double()
  let dx = Array::make(n, 0.0)
  for t = 0; t < n; t = t + 1 {
    let mut s = 0.0
    for k = 0; k < k_len; k = k + 1 {
      let ang = pi2 * (k * t).to_double()
      s = s + gd[k * 2] * @math.cos(ang) - gd[k * 2 + 1] * @math.sin(ang)
    }
    dx[t] = s
  }
  @spec.Tensor::from_array(dx, shape=[n])
}

///|
fn irfft_vjp(
  g : @spec.Tensor,
  k_len : Int32,
  n : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let gd = g.to_doubles()
  let pi2 = 2.0 * @math.PI / n.to_double()
  let scale = 1.0 / n.to_double()
  let out = Array::make(k_len * 2, 0.0)
  for k = 0; k < k_len; k = k + 1 {
    let w = if k == 0 || (n % 2 == 0 && k == n / 2) { 1.0 } else { 2.0 }
    let mut re = 0.0
    let mut im = 0.0
    for t = 0; t < n; t = t + 1 {
      let ang = pi2 * (k * t).to_double()
      re = re + gd[t] * @math.cos(ang)
      im = im - gd[t] * @math.sin(ang)
    }
    out[k * 2] = w * scale * re
    out[k * 2 + 1] = w * scale * im
  }
  @spec.Tensor::from_array(out, shape=[k_len, 2])
}

///|
fn jvp_prim_ext(
  op : @spec.PrimOp,
  primals : Array[@spec.Tensor],
  tangents : Array[@spec.Tensor],
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  match op {
    @spec.Cast(dt) => (primals[0].cast(dtype=dt), tangents[0].cast(dtype=dt))
    @spec.Slice(start~, end~, axis~) =>
      (
        primals[0].slice_axis(start~, end~, axis~),
        tangents[0].slice_axis(start~, end~, axis~),
      )
    @spec.Concat(axis~) =>
      (@spec.concat(primals, axis~), @spec.concat(tangents, axis~))
    @spec.Pad(before~, after~, axis~, value~) =>
      (
        @spec.pad(primals[0], before~, after~, axis~, value~),
        @spec.pad(tangents[0], before~, after~, axis~, value=0.0),
      )
    @spec.Gather(indices~, axis~) =>
      (
        @spec.gather(primals[0], indices, axis~),
        @spec.gather(tangents[0], indices, axis~),
      )
    @spec.ScatterAdd(indices~, axis~, target_dim~) => {
      let _ = target_dim
      (
        @spec.scatter_add(primals[0], primals[1], indices, axis~),
        @spec.scatter_add(tangents[0], tangents[1], indices, axis~),
      )
    }
    @spec.Conv1d(stride~, padding~, dilation~, groups~) => {
      let y = @spec.conv1d_general(
        primals[0],
        primals[1],
        stride~,
        padding~,
        dilation~,
        groups~,
      )
      let dy = @spec.conv1d_general(
          tangents[0],
          primals[1],
          stride~,
          padding~,
          dilation~,
          groups~,
        ) +
        @spec.conv1d_general(
          primals[0],
          tangents[1],
          stride~,
          padding~,
          dilation~,
          groups~,
        )
      (y, dy)
    }
    @spec.Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) => {
      let y = @spec.conv2d_general(
        primals[0],
        primals[1],
        stride_h~,
        stride_w~,
        pad_h~,
        pad_w~,
        dil_h~,
        dil_w~,
        groups~,
      )
      let dy = @spec.conv2d_general(
          tangents[0],
          primals[1],
          stride_h~,
          stride_w~,
          pad_h~,
          pad_w~,
          dil_h~,
          dil_w~,
          groups~,
        ) +
        @spec.conv2d_general(
          primals[0],
          tangents[1],
          stride_h~,
          stride_w~,
          pad_h~,
          pad_w~,
          dil_h~,
          dil_w~,
          groups~,
        )
      (y, dy)
    }
    @spec.ReduceWindow(kind~, window~, stride~, padding~) => {
      let y = @spec.reduce_window_1d(
        primals[0],
        kind~,
        window~,
        stride~,
        padding~,
      )
      match kind {
        @spec.Sum | @spec.Avg => {
          let dy = @spec.reduce_window_1d(
            tangents[0],
            kind~,
            window~,
            stride~,
            padding~,
          )
          (y, dy)
        }
        @spec.Max => {
          let xsh = primals[0].shape()
          let l_in = xsh[xsh.length() - 1]
          let l_out = y.shape()[y.ndim() - 1]
          let outer = prod_i32(xsh) / l_in
          let xd = primals[0].to_doubles()
          let td = tangents[0].to_doubles()
          let out = Array::make(outer * l_out, 0.0)
          for o = 0; o < outer; o = o + 1 {
            for ol = 0; ol < l_out; ol = ol + 1 {
              let mut bv = -1.0e308
              let mut bi = -1
              for ki = 0; ki < window; ki = ki + 1 {
                let il = ol * stride - padding + ki
                if il >= 0 && il < l_in && xd[o * l_in + il] > bv {
                  bv = xd[o * l_in + il]
                  bi = il
                }
              }
              if bi >= 0 {
                out[o * l_out + ol] = td[o * l_in + bi]
              }
            }
          }
          (y, @spec.Tensor::from_array(out, shape=y.shape()))
        }
      }
    }
    @spec.Einsum(spec~) => {
      let y = @spec.einsum(spec, primals)
      let mut dy = same_shape_zeros(y)
      for i = 0; i < primals.length(); i = i + 1 {
        let args = primals.copy()
        args[i] = tangents[i]
        dy = dy + @spec.einsum(spec, args)
      }
      (y, dy)
    }
    @spec.LogSumExp(axis~) => {
      let y = @spec.logsumexp(primals[0], axis?)
      let y_exp = y.reshape(keep_dim_shape(primals[0].shape(), axis))
      let weights = (primals[0] - y_exp).exp()
      let dy = match axis {
        None => (weights * tangents[0]).sum()
        Some(a) => (weights * tangents[0]).sum(axis=a)
      }
      (y, dy)
    }
    @spec.LogSumExpPair => {
      let y = @spec.logsumexp_pair(primals[0], primals[1])
      let wa = (primals[0] - y).exp()
      let wb = (primals[1] - y).exp()
      (y, wa * tangents[0] + wb * tangents[1])
    }
    @spec.Softplus => {
      let y = @spec.softplus(primals[0])
      (y, primals[0].sigmoid() * tangents[0])
    }
    @spec.Log1p => {
      let y = @spec.log1p(primals[0])
      (y, tangents[0] / (@spec.Tensor::scalar(1.0) + primals[0]))
    }
    @spec.Expm1 => {
      let y = @spec.expm1(primals[0])
      (y, primals[0].exp() * tangents[0])
    }
    @spec.Cholesky => {
      let l = @spec.cholesky(primals[0])
      let l_nd = l.to_ndarray()
      let da_nd = tangents[0].to_ndarray()
      let n = l.shape()[0]
      // X = L^{-1} dA L^{-T}
      let t1 = solve_tri_nd(l_nd, da_nd, true, false)
      let t1_t = @moonvec.transpose(t1, axes=[1, 0]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let t2_t = solve_tri_nd(l_nd, t1_t, true, false)
      let x_arr = mat_tr_d(
        t2_t.to_doubles() catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
        n,
        n,
      )
      let phi = phi_tril(x_arr, n)
      let ld = l.to_doubles()
      let dl = mat_mul_d(ld, n, n, phi, n)
      (l, @spec.Tensor::from_array(dl, shape=[n, n]))
    }
    @spec.SolveTriangular(lower~, trans~) => {
      let x = @spec.solve_triangular(primals[0], primals[1], lower~, trans~)
      let rhs = tangents[1] -
        (if trans {
          tangents[0].transpose().matmul(x)
        } else {
          tangents[0].matmul(x)
        })
      let dx = @spec.solve_triangular(primals[0], rhs, lower~, trans~)
      (x, dx)
    }
    @spec.SvdValues => {
      let a_nd = primals[0].to_ndarray()
      let (u, s, vt) = @linalg.svd(a_nd) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let sh = primals[0].shape()
      let (m, n) = (sh[0], sh[1])
      let k = if m < n { m } else { n }
      let ud = u.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let vtd = vt.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let da = tangents[0].to_doubles()
      let ds = Array::make(k, 0.0)
      for r = 0; r < k; r = r + 1 {
        let mut acc = 0.0
        for i = 0; i < m; i = i + 1 {
          for j = 0; j < n; j = j + 1 {
            acc = acc + ud[i * m + r] * da[i * n + j] * vtd[r * n + j]
          }
        }
        ds[r] = acc
      }
      (@spec.Eager(s), @spec.Tensor::from_array(ds, shape=[k]))
    }
    @spec.Rfft => (@spec.rfft(primals[0]), @spec.rfft(tangents[0]))
    @spec.Irfft(n~) =>
      (@spec.irfft(primals[0], n~), @spec.irfft(tangents[0], n~))
    @spec.CustomVjp(_) =>
      raise @spec.UnsupportedPrimitive(
        "custom_vjp has no JVP rule; use custom_jvp or vjp",
      )
    @spec.CustomJvp(id~) => {
      let entry = @spec.lookup_custom_jvp(id)
      (entry.jvp_fn)(primals, tangents)
    }
    _ => raise @spec.UnsupportedPrimitive("unhandled jvp primitive")
  }
}

///|
fn vjp_prim_ext(
  op : @spec.PrimOp,
  inputs : Array[@spec.Tensor],
  output : @spec.Tensor,
  cotangent : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  match op {
    @spec.Cast(_) => [cotangent.cast(dtype=inputs[0].dtype())]
    @spec.Slice(start~, end~, axis~) => {
      let sh = inputs[0].shape()
      let ax = norm_ax(axis, sh.length())
      let after = sh[ax] - end
      let eff_after = if after < 0 { 0 } else { after }
      let eff_before = if start < 0 { 0 } else { start }
      [
        @spec.pad(
          cotangent,
          before=eff_before,
          after=eff_after,
          axis=ax,
          value=0.0,
        ),
      ]
    }
    @spec.Concat(axis~) => {
      let ax = norm_ax(axis, inputs[0].ndim())
      let grads : Array[@spec.Tensor] = []
      let mut offset = 0
      for inp in inputs {
        let len = inp.shape()[ax]
        grads.push(
          cotangent.slice_axis(start=offset, end=offset + len, axis=ax),
        )
        offset = offset + len
      }
      grads
    }
    @spec.Pad(before~, after~, axis~, ..) => {
      let ax = norm_ax(axis, inputs[0].ndim())
      let dim = inputs[0].shape()[ax]
      let _ = after
      [cotangent.slice_axis(start=before, end=before + dim, axis=ax)]
    }
    @spec.Gather(indices~, axis~) => {
      let z = same_shape_zeros(inputs[0])
      [@spec.scatter_add(z, cotangent, indices, axis~)]
    }
    @spec.ScatterAdd(indices~, axis~, target_dim~) => {
      let _ = target_dim
      [cotangent, @spec.gather(cotangent, indices, axis~)]
    }
    @spec.Conv1d(stride~, padding~, dilation~, groups~) => {
      let (dx, dw) = conv1d_vjp(
        inputs[0],
        inputs[1],
        cotangent,
        stride,
        padding,
        dilation,
        groups,
      )
      [dx, dw]
    }
    @spec.Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) => {
      let (dx, dw) = conv2d_vjp(
        inputs[0],
        inputs[1],
        cotangent,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
      )
      [dx, dw]
    }
    @spec.ReduceWindow(kind~, window~, stride~, padding~) =>
      [reduce_window_vjp(inputs[0], cotangent, kind, window, stride, padding)]
    @spec.Einsum(spec~) => einsum_vjp(spec, inputs, cotangent)
    @spec.LogSumExp(axis~) => {
      let y_exp = output.reshape(keep_dim_shape(inputs[0].shape(), axis))
      let g_exp = cotangent.reshape(keep_dim_shape(inputs[0].shape(), axis))
      [g_exp * (inputs[0] - y_exp).exp()]
    }
    @spec.LogSumExpPair => {
      let wa = (inputs[0] - output).exp()
      let wb = (inputs[1] - output).exp()
      [
        unbroadcast_to(cotangent * wa, inputs[0].shape()),
        unbroadcast_to(cotangent * wb, inputs[1].shape()),
      ]
    }
    @spec.Softplus => [cotangent * inputs[0].sigmoid()]
    @spec.Log1p => [cotangent / (@spec.Tensor::scalar(1.0) + inputs[0])]
    @spec.Expm1 => [cotangent * inputs[0].exp()]
    @spec.Cholesky => {
      let l_nd = output.to_ndarray()
      let n = output.shape()[0]
      let ld = output.to_doubles()
      let lbar = cotangent.to_doubles()
      // P = phi(L^T * L_bar)
      let lt = mat_tr_d(ld, n, n)
      let p = phi_tril(mat_mul_d(lt, n, n, lbar, n), n)
      // S = P + P^T
      let s = Array::make(n * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          s[i * n + j] = p[i * n + j] + p[j * n + i]
        }
      }
      // dA = 0.5 * L^{-T} * S * L^{-1}
      let s_nd = @moonvec.from_doubles(s, [n, n]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let u1 = solve_tri_nd(l_nd, s_nd, true, true)
      let u1_t = @moonvec.transpose(u1, axes=[1, 0]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let u2_t = solve_tri_nd(l_nd, u1_t, true, true)
      let da_raw = mat_tr_d(
        u2_t.to_doubles() catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
        n,
        n,
      )
      let da = da_raw.map(fn(v) { 0.5 * v })
      [@spec.Tensor::from_array(da, shape=[n, n])]
    }
    @spec.SolveTriangular(lower~, trans~) => {
      let a_nd = inputs[0].to_ndarray()
      let db_nd = solve_tri_nd(a_nd, cotangent.to_ndarray(), lower, !trans)
      let db = @spec.Eager(db_nd)
      let n = inputs[0].shape()[0]
      let da_full = if trans {
        -output.matmul(db.transpose())
      } else {
        -db.matmul(output.transpose())
      }
      let da = @spec.Tensor::from_array(
        mask_tri(da_full.to_doubles(), n, lower),
        shape=[n, n],
      )
      [da, db]
    }
    @spec.SvdValues => {
      let (u, _, vt) = @linalg.svd(inputs[0].to_ndarray()) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let sh = inputs[0].shape()
      let (m, n) = (sh[0], sh[1])
      let k = if m < n { m } else { n }
      let ud = u.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let vtd = vt.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let gd = cotangent.to_doubles()
      let da = Array::make(m * n, 0.0)
      for i = 0; i < m; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          let mut acc = 0.0
          for r = 0; r < k; r = r + 1 {
            acc = acc + ud[i * m + r] * gd[r] * vtd[r * n + j]
          }
          da[i * n + j] = acc
        }
      }
      [@spec.Tensor::from_array(da, shape=[m, n])]
    }
    @spec.Rfft => [rfft_vjp(cotangent, inputs[0].shape()[0])]
    @spec.Irfft(n~) => [irfft_vjp(cotangent, inputs[0].shape()[0], n)]
    _ => raise @spec.UnsupportedPrimitive("unhandled vjp primitive")
  }
}
