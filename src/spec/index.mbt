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
/// Gathers slices at `indices` along `axis`.
pub fn gather(
  x : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(Gather(indices~, axis~), [x])
}

///|
/// Differentiably gathers elements at explicit multi-dimensional coordinate tuples `coords`.
pub fn gather_nd(
  x : Tensor,
  coords : Array[Array[Int32]],
) -> Tensor raise Refused {
  let sh = x.shape()
  let st = row_major_strides(sh)
  let flat_idx : Array[Int32] = []
  for coord in coords {
    if coord.length() != sh.length() {
      raise RankMismatch("gather_nd coordinate rank mismatch")
    }
    let mut off = 0
    for d = 0; d < sh.length(); d = d + 1 {
      let c = coord[d]
      if c < 0 || c >= sh[d] {
        raise InvalidArgument(
          "gather_nd coord \{c} out of bounds for dim \{sh[d]}",
        )
      }
      off = off + c * st[d]
    }
    flat_idx.push(off)
  }
  gather(x.reshape([prod(sh)]), flat_idx, axis=0)
}

///|
/// Differentiably scatters and adds `updates` into `base` at multi-dimensional coordinate tuples `coords`.
pub fn scatter_nd(
  base : Tensor,
  coords : Array[Array[Int32]],
  updates : Tensor,
) -> Tensor raise Refused {
  let sh = base.shape()
  let st = row_major_strides(sh)
  let flat_idx : Array[Int32] = []
  for coord in coords {
    if coord.length() != sh.length() {
      raise RankMismatch("scatter_nd coordinate rank mismatch")
    }
    let mut off = 0
    for d = 0; d < sh.length(); d = d + 1 {
      let c = coord[d]
      if c < 0 || c >= sh[d] {
        raise InvalidArgument(
          "scatter_nd coord \{c} out of bounds for dim \{sh[d]}",
        )
      }
      off = off + c * st[d]
    }
    flat_idx.push(off)
  }
  scatter_add(
    base.reshape([prod(sh)]),
    updates.reshape([flat_idx.length()]),
    flat_idx,
    axis=0,
  ).reshape(sh)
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
      let owner = Array::make(out.length(), -1)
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
