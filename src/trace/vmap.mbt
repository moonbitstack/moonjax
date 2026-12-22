// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn move_axis_nd(
  x : @spec.Tensor,
  src : Int32,
  dst : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let ndim = x.ndim()
  let s = norm_ax(src, ndim)
  let d = norm_ax(dst, ndim)
  if s == d {
    return x
  }
  let axes : Array[Int32] = []
  for i = 0; i < ndim; i = i + 1 {
    if i != s {
      axes.push(i)
    }
  }
  let perm : Array[Int32] = []
  for i = 0; i < axes.length(); i = i + 1 {
    if i == d {
      perm.push(s)
    }
    perm.push(axes[i])
  }
  if d >= axes.length() {
    perm.push(s)
  }
  x.transpose(axes=perm)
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
/// Vectorising map with arbitrary input and output batch axes.
pub fn vmap_axes(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  in_axis~ : Int32 = 0,
  out_axis~ : Int32 = 0,
) -> @spec.Tensor raise @spec.Refused {
  let moved = move_axis_nd(x, in_axis, 0)
  let b = moved.shape()[0]
  let outs : Array[@spec.Tensor] = []
  for i = 0; i < b; i = i + 1 {
    outs.push(f(moved[i]))
  }
  let stacked = @spec.stack(outs, axis=0)
  move_axis_nd(stacked, 0, out_axis)
}

///|
/// Two-argument vectorising map supporting `None` (unmapped broadcast) axes.
pub fn vmap2(
  f : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  y : @spec.Tensor,
  in_axes~ : (Int32?, Int32?) = (Some(0), Some(0)),
  out_axis~ : Int32 = 0,
) -> @spec.Tensor raise @spec.Refused {
  let (ax0, ax1) = in_axes
  let mx = match ax0 {
    Some(a) => Some(move_axis_nd(x, a, 0))
    None => None
  }
  let my = match ax1 {
    Some(a) => Some(move_axis_nd(y, a, 0))
    None => None
  }
  let b = match (mx, my) {
    (Some(tx), Some(ty)) => {
      if tx.shape()[0] != ty.shape()[0] {
        raise @spec.ShapeMismatch("vmap2 batch sizes must match")
      }
      tx.shape()[0]
    }
    (Some(tx), None) => tx.shape()[0]
    (None, Some(ty)) => ty.shape()[0]
    (None, None) =>
      raise @spec.InvalidArgument("vmap2 requires at least one mapped axis")
  }
  let outs : Array[@spec.Tensor] = []
  for i = 0; i < b; i = i + 1 {
    let xi = match mx {
      Some(tx) => tx[i]
      None => x
    }
    let yi = match my {
      Some(ty) => ty[i]
      None => y
    }
    outs.push(f(xi, yi))
  }
  let stacked = @spec.stack(outs, axis=0)
  move_axis_nd(stacked, 0, out_axis)
}

///|
/// Pytree-aware vectorising map batching every leaf along axis 0.
pub fn[T : @spec.Pytree, U : @spec.Pytree] vmap_pytree(
  f : (T) -> U raise @spec.Refused,
  x : T,
) -> U raise @spec.Refused {
  let (leaves, def) = T::flatten(x)
  if leaves.is_empty() {
    raise @spec.InvalidArgument("vmap_pytree requires at least one leaf")
  }
  let batch = leaves[0].shape()[0]
  let out_batches : Array[Array[@spec.Tensor]] = []
  let mut out_def_opt : @spec.TreeDef? = None
  for i = 0; i < batch; i = i + 1 {
    let sliced : Array[@spec.Tensor] = []
    for l in leaves {
      sliced.push(l[i])
    }
    let xi = T::unflatten(def, sliced[:])
    let yi = f(xi)
    let (ol, od) = U::flatten(yi)
    out_def_opt = Some(od)
    if out_batches.is_empty() {
      for _j = 0; _j < ol.length(); _j = _j + 1 {
        out_batches.push([])
      }
    }
    for j = 0; j < ol.length(); j = j + 1 {
      out_batches[j].push(ol[j])
    }
  }
  let stacked : Array[@spec.Tensor] = []
  for ob in out_batches {
    stacked.push(@spec.stack(ob, axis=0))
  }
  match out_def_opt {
    Some(od) => U::unflatten(od, stacked[:])
    None => raise @spec.InvalidArgument("vmap_pytree produced no output")
  }
}

///|
/// Zero-allocation static abstract shape evaluation (`jax.eval_shape`).
/// Runs `f` purely over `Symbolic` placeholders so billion-parameter graphs cost `O(1)` memory.
pub fn eval_shape(
  f : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused,
  input_specs : Array[@spec.ShapedArray],
) -> Array[@spec.ShapedArray] raise @spec.Refused {
  let syms = input_specs.map(fn(a) { @spec.Symbolic(a) })
  let outs = f(syms)
  outs.map(fn(t) { t.aval() })
}
