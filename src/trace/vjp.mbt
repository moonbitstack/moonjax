// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
    Tanh => [cotangent * (@spec.Tensor::scalar(1.0) - output * output)]
    Sin => [cotangent * inputs[0].cos()]
    Cos => [-cotangent * inputs[0].sin()]
    Sqrt => [cotangent / (@spec.Tensor::scalar(2.0) * output)]
    Abs => {
      let nd = inputs[0].to_ndarray()
      let mask = @spec.Eager(
        @moonvec.greater(nd, @moonvec.zeros(nd.shape(), dtype=nd.dtype())) catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
      )
      [
        cotangent *
        @spec.select(
          mask,
          @spec.Tensor::scalar(1.0),
          @spec.Tensor::scalar(-1.0),
        ),
      ]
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
    Sigmoid => [cotangent * output * (@spec.Tensor::scalar(1.0) - output)]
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
      [
        (cotangent * @spec.Tensor::scalar(1.0 / n.to_double())).broadcast_to(
          inputs[0].shape(),
        ),
      ]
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
    let (ov, oid) = tr.unbox(f(tx))
    @spec.pop_handler()
    (ov, oid, xid)
  }
  (
    out_val,
    fn(cotan : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
      tr.backward_pass(out_id, cotan, [x_id])[0]
    },
  )
}

///|
/// Pytree-aware reverse-mode vector-Jacobian product `vjp_pytree`.
pub fn[In : @spec.Pytree, Out : @spec.Pytree] vjp_pytree(
  f : (In) -> Out raise @spec.Refused,
  primals : In,
) -> (Out, (Out) -> In raise @spec.Refused) raise @spec.Refused {
  let (leaves, idef) = In::flatten(primals)
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_ids, in_ids) = {
    errdefer @spec.pop_handler()
    let t_leaves : Array[@spec.Tensor] = []
    let iids : Array[Int32] = []
    for l in leaves {
      let tl = tr.box_val(l)
      iids.push(
        match tl {
          Traced(h) => h.id
          _ => 0
        },
      )
      t_leaves.push(tl)
    }
    let ty = f(In::unflatten(idef, t_leaves[:]))
    let (out_leaves, odef) = Out::flatten(ty)
    let ovals : Array[@spec.Tensor] = []
    let oids : Array[Int32?] = []
    for ol in out_leaves {
      let (ov, oid) = tr.unbox(ol)
      ovals.push(ov)
      oids.push(oid)
    }
    @spec.pop_handler()
    (Out::unflatten(odef, ovals[:]), oids, iids)
  }
  let pb = fn(cotan : Out) -> In raise @spec.Refused {
    let (cleaves, _) = Out::flatten(cotan)
    let acc : Array[@spec.Tensor] = []
    for i = 0; i < in_ids.length(); i = i + 1 {
      acc.push(same_shape_zeros(leaves[i]))
    }
    for j = 0; j < out_ids.length(); j = j + 1 {
      let gs = tr.backward_pass(out_ids[j], cleaves[j], in_ids)
      for i = 0; i < acc.length(); i = i + 1 {
        acc[i] = acc[i] + gs[i]
      }
    }
    In::unflatten(idef, acc[:])
  }
  (out_val, pb)
}
