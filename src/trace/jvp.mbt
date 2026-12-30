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
      let (yp, yt) = (@spec.lookup_custom_jvp(id).jvp_fn)(ps, ts)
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
  let d = tr.unbox(f(tr.box_dual(primal, tangent)))
  (d.primal, d.tangent)
}

///|
/// Pytree-aware forward-mode Jacobian-vector product `jvp_pytree`.
pub fn[In : @spec.Pytree, Out : @spec.Pytree] jvp_pytree(
  f : (In) -> Out raise @spec.Refused,
  primals : In,
  tangents : In,
) -> (Out, Out) raise @spec.Refused {
  let (ps, pdef) = In::flatten(primals)
  let (ts, _) = In::flatten(tangents)
  let lv = @spec.current_level() + 1
  let tr : JvpTrace = { lv, next_id: 0, duals: Map([]), }
  @spec.push_handler(tr)
  defer @spec.pop_handler()
  let boxed : Array[@spec.Tensor] = []
  for i = 0; i < ps.length(); i = i + 1 {
    boxed.push(tr.box_dual(ps[i], ts[i]))
  }
  let out = f(In::unflatten(pdef, boxed[:]))
  let (outs, odef) = Out::flatten(out)
  let out_ps : Array[@spec.Tensor] = []
  let out_ts : Array[@spec.Tensor] = []
  for o in outs {
    let d = tr.unbox(o)
    out_ps.push(d.primal)
    out_ts.push(d.tangent)
  }
  (Out::unflatten(odef, out_ps[:]), Out::unflatten(odef, out_ts[:]))
}

///|
/// Forward linearization returning `(primal_out, tangent_fn)` (`jax.linearize`).
pub fn linearize(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  primal : @spec.Tensor,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let (y, _) = jvp(f, primal, same_shape_zeros(primal))
  (
    y,
    fn(t : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
      jvp(f, primal, t).1
    },
  )
}
