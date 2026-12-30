// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Index of maximum value along `axis` (non-differentiable integer array).
pub fn argmax(x : Tensor, axis~ : Int32 = -1) -> Array[Int32] raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let dim = sh[ax]
  let xd = nd_to_doubles(x.to_ndarray())
  let out_sh : Array[Int32] = []
  for i = 0; i < sh.length(); i = i + 1 {
    if i != ax {
      out_sh.push(sh[i])
    }
  }
  let in_st = row_major_strides(sh)
  let out_st = if out_sh.is_empty() { [] } else { row_major_strides(out_sh) }
  let out_n = prod(out_sh)
  let out = Array::make(out_n, 0)
  for oidx = 0; oidx < out_n; oidx = oidx + 1 {
    let mut rem = oidx
    let mut base = 0
    let mut oi = 0
    for d = 0; d < sh.length(); d = d + 1 {
      if d != ax {
        let c = rem / out_st[oi]
        rem = rem % out_st[oi]
        base = base + c * in_st[d]
        oi = oi + 1
      }
    }
    let mut best = xd[base]
    let mut bk = 0
    for k = 1; k < dim; k = k + 1 {
      let v = xd[base + k * in_st[ax]]
      if v > best {
        best = v
        bk = k
      }
    }
    out[oidx] = bk
  }
  out
}

///|
/// Index of minimum value along `axis`.
pub fn argmin(x : Tensor, axis~ : Int32 = -1) -> Array[Int32] raise Refused {
  argmax(-x, axis~)
}

///|
/// Returns sort permutation indices of a 1D tensor.
pub fn argsort(
  x : Tensor,
  descending~ : Bool = false,
) -> Array[Int32] raise Refused {
  let xd = nd_to_doubles(x.to_ndarray())
  let idx = Array::makei(xd.length(), i => i)
  idx.sort_by((a, b) => {
    if descending {
      if xd[a] > xd[b] {
        -1
      } else if xd[a] < xd[b] {
        1
      } else {
        0
      }
    } else if xd[a] < xd[b] {
      -1
    } else if xd[a] > xd[b] {
      1
    } else {
      0
    }
  })
  idx
}

///|
/// Differentiably sorts a 1D tensor by gathering along `argsort`.
pub fn sort_1d(x : Tensor, descending~ : Bool = false) -> Tensor raise Refused {
  let perm = argsort(x, descending~)
  gather(x, perm, axis=0)
}

///|
/// Returns `(values, indices)` for the top-`k` largest elements of a 1D tensor with exact scatter VJP.
pub fn topk(x : Tensor, k~ : Int32) -> (Tensor, Array[Int32]) raise Refused {
  let n = x.size()
  if k < 0 || k > n {
    raise InvalidArgument("topk k=\{k} out of range for size \{n}")
  }
  let top_idx_ref : Ref[Array[Int32]] = { val: [], }
  let vals = custom_vjp(
    ins => {
      let perm = argsort(ins[0], descending=true)
      let top_idx = perm[:k].to_owned()
      top_idx_ref.val = top_idx
      let idx_t = Tensor::from_array(top_idx.map(i => i.to_double()), shape=[k])
      (
        Tensor::from_array(
          nd_to_doubles(eval_gather(ins[0].to_ndarray(), top_idx, 0)),
          shape=[k],
        ),
        [idx_t],
      )
    },
    (res, g) => {
      let idx = nd_to_doubles(res[0].to_ndarray()).map(v => v.to_int())
      let gd = nd_to_doubles(g.to_ndarray())
      let out = Array::make(n, 0.0)
      for i = 0; i < idx.length(); i = i + 1 {
        out[idx[i]] = out[idx[i]] + gd[i]
      }
      [Tensor::from_array(out, shape=x.shape(), dtype=x.dtype())]
    },
    [x],
  )
  (vals, top_idx_ref.val)
}
