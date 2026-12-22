// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Reduction modes for `scatter_reduce`.
#derive(Eq, @debug.Debug)
pub(all) enum ScatterMode {
  Add
  Max
  Min
  Mean
}

///|
/// Evaluates a slice along `axis`.
pub fn eval_slice(
  nd : @moonvec.NDArray,
  start : Int32,
  end : Int32,
  axis : Int32,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  let ax = norm_axis(axis, sh.length())
  let dim = sh[ax]
  let s = if start < 0 { 0 } else if start > dim { dim } else { start }
  let e = if end < s { s } else if end > dim { dim } else { end }
  let out_sh = sh.copy()
  out_sh[ax] = e - s
  let data = nd_to_doubles(nd)
  let in_st = row_major_strides(sh)
  let out_n = prod(out_sh)
  let out = Array::make(out_n, 0.0)
  let out_st = row_major_strides(out_sh)
  for idx = 0; idx < out_n; idx = idx + 1 {
    let mut rem = idx
    let mut src = 0
    for d = 0; d < out_sh.length(); d = d + 1 {
      let c = rem / out_st[d]
      rem = rem % out_st[d]
      let sc = if d == ax { c + s } else { c }
      src = src + sc * in_st[d]
    }
    out[idx] = data[src]
  }
  @moonvec.from_doubles(out, out_sh, dtype=nd.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Evaluates constant padding along `axis`.
pub fn eval_pad(
  nd : @moonvec.NDArray,
  before : Int32,
  after : Int32,
  axis : Int32,
  value : Double,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  let ax = norm_axis(axis, sh.length())
  if before < 0 || after < 0 {
    raise InvalidArgument("pad widths must be non-negative")
  }
  let out_sh = sh.copy()
  out_sh[ax] = sh[ax] + before + after
  let data = nd_to_doubles(nd)
  let in_st = row_major_strides(sh)
  let out_n = prod(out_sh)
  let out = Array::make(out_n, value)
  let out_st = row_major_strides(out_sh)
  let in_n = prod(sh)
  for idx = 0; idx < in_n; idx = idx + 1 {
    let mut rem = idx
    let mut dst = 0
    for d = 0; d < sh.length(); d = d + 1 {
      let c = rem / in_st[d]
      rem = rem % in_st[d]
      let dc = if d == ax { c + before } else { c }
      dst = dst + dc * out_st[d]
    }
    out[dst] = data[idx]
  }
  @moonvec.from_doubles(out, out_sh, dtype=nd.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Evaluates index gather along `axis`.
pub fn eval_gather(
  nd : @moonvec.NDArray,
  indices : Array[Int32],
  axis : Int32,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  let ax = norm_axis(axis, sh.length())
  let dim = sh[ax]
  for ix in indices {
    if ix < 0 || ix >= dim {
      raise InvalidArgument("gather index \{ix} out of bounds for dim \{dim}")
    }
  }
  let out_sh = sh.copy()
  out_sh[ax] = indices.length()
  let data = nd_to_doubles(nd)
  let in_st = row_major_strides(sh)
  let out_st = row_major_strides(out_sh)
  let out_n = prod(out_sh)
  let out = Array::make(out_n, 0.0)
  for idx = 0; idx < out_n; idx = idx + 1 {
    let mut rem = idx
    let mut src = 0
    for d = 0; d < out_sh.length(); d = d + 1 {
      let c = rem / out_st[d]
      rem = rem % out_st[d]
      let sc = if d == ax { indices[c] } else { c }
      src = src + sc * in_st[d]
    }
    out[idx] = data[src]
  }
  @moonvec.from_doubles(out, out_sh, dtype=nd.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Evaluates additive scatter into `base` along `axis`.
pub fn eval_scatter_add(
  base : @moonvec.NDArray,
  updates : @moonvec.NDArray,
  indices : Array[Int32],
  axis : Int32,
  target_dim : Int32,
) -> @moonvec.NDArray raise Refused {
  let bsh = base.shape()
  let ush = updates.shape()
  let ax = norm_axis(axis, bsh.length())
  if bsh[ax] != target_dim || ush[ax] != indices.length() {
    raise ShapeMismatch("scatter_add shape mismatch")
  }
  let out = nd_to_doubles(base).copy()
  let udata = nd_to_doubles(updates)
  let b_st = row_major_strides(bsh)
  let u_st = row_major_strides(ush)
  let u_n = prod(ush)
  for idx = 0; idx < u_n; idx = idx + 1 {
    let mut rem = idx
    let mut dst = 0
    for d = 0; d < ush.length(); d = d + 1 {
      let c = rem / u_st[d]
      rem = rem % u_st[d]
      let dc = if d == ax {
        let ix = indices[c]
        if ix < 0 || ix >= target_dim {
          raise InvalidArgument("scatter_add index \{ix} out of bounds")
        }
        ix
      } else {
        c
      }
      dst = dst + dc * b_st[d]
    }
    out[dst] = out[dst] + udata[idx]
  }
  @moonvec.from_doubles(out, bsh, dtype=base.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Concatenates tensors along `axis`.
pub fn concat(
  tensors : Array[Tensor],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if tensors.is_empty() {
    raise InvalidArgument("concat requires non-empty tensor array")
  }
  dispatch_prim(Concat(axis~), tensors)
}

///|
/// Stacks tensors along a newly inserted `axis`.
pub fn stack(
  tensors : Array[Tensor],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if tensors.is_empty() {
    raise InvalidArgument("stack requires non-empty tensor array")
  }
  let expanded : Array[Tensor] = []
  for t in tensors {
    let sh = t.shape()
    let ax = if axis < 0 { axis + sh.length() + 1 } else { axis }
    let nsh : Array[Int32] = []
    for i = 0; i < ax; i = i + 1 {
      nsh.push(sh[i])
    }
    nsh.push(1)
    for i = ax; i < sh.length(); i = i + 1 {
      nsh.push(sh[i])
    }
    expanded.push(t.reshape(nsh))
  }
  concat(expanded, axis~)
}

///|
/// Pads `x` with `value` before/after along `axis`.
pub fn pad(
  x : Tensor,
  before~ : Int32,
  after~ : Int32,
  axis~ : Int32 = 0,
  value~ : Double = 0.0,
) -> Tensor raise Refused {
  dispatch_prim(Pad(before~, after~, axis~, value~), [x])
}

///|
/// Splits `x` into `sections` equal slices along `axis`.
pub fn split(
  x : Tensor,
  sections~ : Int32,
  axis~ : Int32 = 0,
) -> Array[Tensor] raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  if sections <= 0 || sh[ax] % sections != 0 {
    raise InvalidArgument("dimension not divisible by sections")
  }
  let step = sh[ax] / sections
  let out : Array[Tensor] = []
  for i = 0; i < sections; i = i + 1 {
    out.push(x.slice_axis(start=i * step, end=(i + 1) * step, axis=ax))
  }
  out
}

///|
/// Alias for `split` returning `chunks` slices along `axis`.
pub fn chunk(
  x : Tensor,
  chunks~ : Int32,
  axis~ : Int32 = 0,
) -> Array[Tensor] raise Refused {
  split(x, sections=chunks, axis~)
}

///|
/// Unbinds `x` into a list of rank-`(ndim-1)` slices along `axis`.
pub fn unbind(x : Tensor, axis~ : Int32 = 0) -> Array[Tensor] raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let parts = split(x, sections=sh[ax], axis=ax)
  let out : Array[Tensor] = []
  for p in parts {
    out.push(squeeze(p, axis=ax))
  }
  out
}

///|
/// Gathers slices at `indices` along `axis`.
pub fn gather(
  x : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(Gather(indices~, axis~), [x])
}

///|
/// Differentiably scatters and adds `updates` into `base` at `indices` along `axis`.
pub fn scatter_add(
  base : Tensor,
  updates : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  let ax = norm_axis(axis, base.ndim())
  let target_dim = base.shape()[ax]
  dispatch_prim(ScatterAdd(indices~, axis=ax, target_dim~), [base, updates])
}

///|
/// Pure-functional immutable replacement equivalent to `x.at[indices].set(values)`.
pub fn at_set(
  base : Tensor,
  indices : Array[Int32],
  values : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  let ax = norm_axis(axis, base.ndim())
  custom_vjp(
    ins => {
      let sh = ins[0].shape()
      let out = nd_to_doubles(ins[0].to_ndarray()).copy()
      let vd = nd_to_doubles(ins[1].to_ndarray())
      let vsh = ins[1].shape()
      let bst = row_major_strides(sh)
      let vst = row_major_strides(vsh)
      let vn = prod(vsh)
      for i = 0; i < vn; i = i + 1 {
        let mut rem = i
        let mut dst = 0
        for d = 0; d < vsh.length(); d = d + 1 {
          let c = rem / vst[d]
          rem = rem % vst[d]
          let dc = if d == ax { indices[c] } else { c }
          dst = dst + dc * bst[d]
        }
        out[dst] = vd[i]
      }
      (Tensor::from_array(out, shape=sh, dtype=ins[0].dtype()), [])
    },
    (_res, g) => {
      let sh = base.shape()
      let gb = nd_to_doubles(g.to_ndarray()).copy()
      let gv = nd_to_doubles(eval_gather(g.to_ndarray(), indices, ax))
      let bst = row_major_strides(sh)
      let vsh = values.shape()
      let vst = row_major_strides(vsh)
      let vn = prod(vsh)
      for i = 0; i < vn; i = i + 1 {
        let mut rem = i
        let mut dst = 0
        for d = 0; d < vsh.length(); d = d + 1 {
          let c = rem / vst[d]
          rem = rem % vst[d]
          let dc = if d == ax { indices[c] } else { c }
          dst = dst + dc * bst[d]
        }
        gb[dst] = 0.0
      }
      [
        Tensor::from_array(gb, shape=sh, dtype=base.dtype()),
        Tensor::from_array(gv, shape=vsh, dtype=values.dtype()),
      ]
    },
    [base, values],
  )
}

///|
/// Pure-functional immutable additive scatter equivalent to `x.at[indices].add(values)`.
pub fn at_add(
  base : Tensor,
  indices : Array[Int32],
  values : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  scatter_add(base, values, indices, axis~)
}

///|
/// Pure-functional elementwise max scatter equivalent to `x.at[indices].max(values)`.
pub fn at_max(
  base : Tensor,
  indices : Array[Int32],
  values : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  scatter_reduce(base, values, indices, mode=Max, axis~)
}

///|
/// Differentiable scatter reduction (`Add`, `Max`, `Min`, `Mean`) supporting duplicate indices.
pub fn scatter_reduce(
  base : Tensor,
  updates : Tensor,
  indices : Array[Int32],
  mode~ : ScatterMode = Add,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  let ax = norm_axis(axis, base.ndim())
  match mode {
    Add => return scatter_add(base, updates, indices, axis=ax)
    _ => ()
  }
  custom_vjp(
    ins => {
      let sh = ins[0].shape()
      let ush = ins[1].shape()
      let bd = nd_to_doubles(ins[0].to_ndarray())
      let ud = nd_to_doubles(ins[1].to_ndarray())
      let out = bd.copy()
      let cnt = Array::make(out.length(), 1.0)
      let owner = Array::make(out.length(), -1) // -1 = base, >= 0 = update index
      let bst = row_major_strides(sh)
      let ust = row_major_strides(ush)
      let un = prod(ush)
      for i = 0; i < un; i = i + 1 {
        let mut rem = i
        let mut dst = 0
        for d = 0; d < ush.length(); d = d + 1 {
          let c = rem / ust[d]
          rem = rem % ust[d]
          let dc = if d == ax { indices[c] } else { c }
          dst = dst + dc * bst[d]
        }
        match mode {
          Max =>
            if ud[i] > out[dst] {
              out[dst] = ud[i]
              owner[dst] = i
            }
          Min =>
            if ud[i] < out[dst] {
              out[dst] = ud[i]
              owner[dst] = i
            }
          Mean => {
            out[dst] = out[dst] + ud[i]
            cnt[dst] = cnt[dst] + 1.0
          }
          Add => ()
        }
      }
      if mode == Mean {
        for j = 0; j < out.length(); j = j + 1 {
          out[j] = out[j] / cnt[j]
        }
      }
      let owner_t = Tensor::from_array(owner.map(v => v.to_double()), shape=[
        owner.length(),
      ])
      let cnt_t = Tensor::from_array(cnt, shape=[cnt.length()])
      (
        Tensor::from_array(out, shape=sh, dtype=ins[0].dtype()),
        [owner_t, cnt_t],
      )
    },
    (res, g) => {
      let sh = base.shape()
      let ush = updates.shape()
      let gd = nd_to_doubles(g.to_ndarray())
      let owner = nd_to_doubles(res[0].to_ndarray())
      let cnt = nd_to_doubles(res[1].to_ndarray())
      let gb = Array::make(prod(sh), 0.0)
      let gu = Array::make(prod(ush), 0.0)
      match mode {
        Max | Min =>
          for j = 0; j < gd.length(); j = j + 1 {
            let own = owner[j].to_int()
            if own < 0 {
              gb[j] = gd[j]
            } else {
              gu[own] = gu[own] + gd[j]
            }
          }
        Mean => {
          for j = 0; j < gd.length(); j = j + 1 {
            gb[j] = gd[j] / cnt[j]
          }
          let bst = row_major_strides(sh)
          let ust = row_major_strides(ush)
          let un = prod(ush)
          for i = 0; i < un; i = i + 1 {
            let mut rem = i
            let mut dst = 0
            for d = 0; d < ush.length(); d = d + 1 {
              let c = rem / ust[d]
              rem = rem % ust[d]
              let dc = if d == ax { indices[c] } else { c }
              dst = dst + dc * bst[d]
            }
            gu[i] = gd[dst] / cnt[dst]
          }
        }
        Add => ()
      }
      [
        Tensor::from_array(gb, shape=sh, dtype=base.dtype()),
        Tensor::from_array(gu, shape=ush, dtype=updates.dtype()),
      ]
    },
    [base, updates],
  )
}

///|
/// Alias for `select(cond, on_true, on_false)`.
pub fn where_(
  cond : Tensor,
  on_true : Tensor,
  on_false : Tensor,
) -> Tensor raise Refused {
  select(cond, on_true, on_false)
}

///|
/// Fills elements where `mask` is non-zero with scalar `value`.
pub fn masked_fill(
  x : Tensor,
  mask : Tensor,
  value : Double,
) -> Tensor raise Refused {
  select(mask, Tensor::scalar(value), x)
}

///|
/// Gathers along a 1D index array (alias for `gather`).
pub fn take_along(
  x : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  gather(x, indices, axis~)
}

///|
/// Removes a size-1 dimension at `axis` (or all size-1 dims if omitted).
pub fn squeeze(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  let sh = x.shape()
  let nsh : Array[Int32] = match axis {
    None => sh.filter(d => d != 1)
    Some(a) => {
      let ax = norm_axis(a, sh.length())
      if sh[ax] != 1 {
        raise ShapeMismatch("cannot squeeze axis \{ax} with dim \{sh[ax]}")
      }
      let out : Array[Int32] = []
      for i = 0; i < sh.length(); i = i + 1 {
        if i != ax {
          out.push(sh[i])
        }
      }
      out
    }
  }
  x.reshape(nsh)
}

///|
/// Inserts a size-1 dimension at `axis`.
pub fn unsqueeze(x : Tensor, axis~ : Int32) -> Tensor raise Refused {
  let sh = x.shape()
  let ax = if axis < 0 { axis + sh.length() + 1 } else { axis }
  if ax < 0 || ax > sh.length() {
    raise InvalidArgument("unsqueeze axis \{axis} out of range")
  }
  let nsh : Array[Int32] = []
  for i = 0; i < ax; i = i + 1 {
    nsh.push(sh[i])
  }
  nsh.push(1)
  for i = ax; i < sh.length(); i = i + 1 {
    nsh.push(sh[i])
  }
  x.reshape(nsh)
}

///|
/// Reverses element order along `axis`.
pub fn flip(x : Tensor, axis~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let n = sh[ax]
  let idxs = Array::makei(n, i => n - 1 - i)
  gather(x, idxs, axis=ax)
}

///|
/// Cyclically shifts elements by `shift` positions along `axis`.
pub fn roll(
  x : Tensor,
  shift~ : Int32,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let n = sh[ax]
  if n == 0 {
    return x
  }
  let s = (shift % n + n) % n
  let idxs = Array::makei(n, i => (i - s + n) % n)
  gather(x, idxs, axis=ax)
}

///|
/// Tiles `x` `reps` times along `axis`.
pub fn tile(
  x : Tensor,
  reps~ : Int32,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if reps <= 0 {
    raise InvalidArgument("tile reps must be positive")
  }
  concat(Array::make(reps, x), axis~)
}

///|
/// Repeats each element `repeats` times along `axis`.
pub fn repeat(
  x : Tensor,
  repeats~ : Int32,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if repeats <= 0 {
    raise InvalidArgument("repeat count must be positive")
  }
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let n = sh[ax]
  let idxs : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    for _r = 0; _r < repeats; _r = _r + 1 {
      idxs.push(i)
    }
  }
  gather(x, idxs, axis=ax)
}

///|
/// Lower-triangular mask of a 2D matrix with diagonal offset `k`.
pub fn tril(x : Tensor, k~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    raise RankMismatch("tril expects 2D tensor")
  }
  let mask = Array::make(sh[0] * sh[1], 0.0)
  for r = 0; r < sh[0]; r = r + 1 {
    for c = 0; c < sh[1]; c = c + 1 {
      if c <= r + k {
        mask[r * sh[1] + c] = 1.0
      }
    }
  }
  x * Tensor::from_array(mask, shape=sh, dtype=x.dtype())
}

///|
/// Upper-triangular mask of a 2D matrix with diagonal offset `k`.
pub fn triu(x : Tensor, k~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    raise RankMismatch("triu expects 2D tensor")
  }
  let mask = Array::make(sh[0] * sh[1], 0.0)
  for r = 0; r < sh[0]; r = r + 1 {
    for c = 0; c < sh[1]; c = c + 1 {
      if c >= r + k {
        mask[r * sh[1] + c] = 1.0
      }
    }
  }
  x * Tensor::from_array(mask, shape=sh, dtype=x.dtype())
}

///|
/// Creates a diagonal 2D matrix from a 1D vector, or extracts diagonal of a 2D matrix.
pub fn diag(x : Tensor) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() == 1 {
    let n = sh[0]
    let eye = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      eye[i * n + i] = 1.0
    }
    x.reshape([n, 1]).broadcast_to([n, n]) *
    Tensor::from_array(eye, shape=[n, n], dtype=x.dtype())
  } else if sh.length() == 2 {
    let n = if sh[0] < sh[1] { sh[0] } else { sh[1] }
    let eye = Array::make(sh[0] * sh[1], 0.0)
    for i = 0; i < n; i = i + 1 {
      eye[i * sh[1] + i] = 1.0
    }
    (x * Tensor::from_array(eye, shape=sh, dtype=x.dtype()))
    .sum(axis=1)
    .slice_axis(start=0, end=n, axis=0)
  } else {
    raise RankMismatch("diag expects 1D or 2D tensor")
  }
}

///|
/// Returns 2D coordinate grids `(xx, yy)` from 1D tensors `xs` and `ys`.
pub fn meshgrid(xs : Tensor, ys : Tensor) -> (Tensor, Tensor) raise Refused {
  let nx = xs.size()
  let ny = ys.size()
  let xx = xs.reshape([1, nx]).broadcast_to([ny, nx])
  let yy = ys.reshape([ny, 1]).broadcast_to([ny, nx])
  (xx, yy)
}

///|
/// Pairwise Euclidean distance matrix `[M, N]` between point clouds `a: [M, D]` and `b: [N, D]`.
pub fn cdist(a : Tensor, b : Tensor) -> Tensor raise Refused {
  let ash = a.shape()
  let bsh = b.shape()
  if ash.length() != 2 || bsh.length() != 2 || ash[1] != bsh[1] {
    raise ShapeMismatch("cdist expects [M, D] and [N, D] tensors")
  }
  let m = ash[0]
  let n = bsh[0]
  let aa = (a * a).sum(axis=1).reshape([m, 1])
  let bb = (b * b).sum(axis=1).reshape([1, n])
  let sq = aa + bb - Tensor::scalar(2.0) * a.matmul(b.transpose())
  (sq.relu() + Tensor::scalar(1.0e-12)).sqrt()
}
