// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Maximum element along optional `axis` (with subgradient routed to argmax).
pub fn max_axis(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let sh = ins[0].shape()
      let xd = nd_to_doubles(ins[0].to_ndarray())
      match axis {
        None => {
          let mut best = xd[0]
          let mut bi = 0
          for i = 1; i < xd.length(); i = i + 1 {
            if xd[i] > best {
              best = xd[i]
              bi = i
            }
          }
          (
            Tensor::scalar(best),
            [Tensor::from_array([bi.to_double()], shape=[1])],
          )
        }
        Some(a) => {
          let ax = norm_axis(a, sh.length())
          let dim = sh[ax]
          let out_sh : Array[Int32] = []
          for i = 0; i < sh.length(); i = i + 1 {
            if i != ax {
              out_sh.push(sh[i])
            }
          }
          let in_st = row_major_strides(sh)
          let out_st = if out_sh.is_empty() {
            []
          } else {
            row_major_strides(out_sh)
          }
          let out_n = prod(out_sh)
          let out = Array::make(out_n, 0.0)
          let idxs = Array::make(out_n, 0.0)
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
            out[oidx] = best
            idxs[oidx] = (base + bk * in_st[ax]).to_double()
          }
          (
            Tensor::from_array(out, shape=out_sh, dtype=ins[0].dtype()),
            [Tensor::from_array(idxs, shape=[out_n])],
          )
        }
      }
    },
    (res, g) => {
      let sh = x.shape()
      let idxs = nd_to_doubles(res[0].to_ndarray())
      let gs = nd_to_doubles(g.to_ndarray())
      let out = Array::make(prod(sh), 0.0)
      for i = 0; i < idxs.length(); i = i + 1 {
        let p = idxs[i].to_int()
        out[p] = out[p] + gs[i]
      }
      [Tensor::from_array(out, shape=sh, dtype=x.dtype())]
    },
    [x],
  )
}

///|
/// Minimum element along optional `axis` (with subgradient routed to argmin).
pub fn min_axis(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  -max_axis(-x, axis?)
}

///|
/// Inclusive cumulative sum along `axis`.
pub fn cumsum(x : Tensor, axis~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let n = sh[ax]
  if n == 0 {
    return x
  }
  let parts : Array[Tensor] = []
  let mut acc = x.slice_axis(start=0, end=1, axis=ax)
  parts.push(acc)
  for i = 1; i < n; i = i + 1 {
    acc = acc + x.slice_axis(start=i, end=i + 1, axis=ax)
    parts.push(acc)
  }
  concat(parts, axis=ax)
}

///|
/// Inclusive cumulative product along `axis`.
pub fn cumprod(x : Tensor, axis~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let n = sh[ax]
  if n == 0 {
    return x
  }
  let parts : Array[Tensor] = []
  let mut acc = x.slice_axis(start=0, end=1, axis=ax)
  parts.push(acc)
  for i = 1; i < n; i = i + 1 {
    acc = acc * x.slice_axis(start=i, end=i + 1, axis=ax)
    parts.push(acc)
  }
  concat(parts, axis=ax)
}
