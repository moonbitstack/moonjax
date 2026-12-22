// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_logsumexp(
  nd : @moonvec.NDArray,
  axis : Int32?,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  let data = nd_to_doubles(nd)
  match axis {
    None => {
      let mut m = -1.0e308
      for v in data {
        if v > m {
          m = v
        }
      }
      if m.is_inf() {
        return @moonvec.from_doubles([m], [], dtype=nd.dtype()) catch {
          err => raise ShapeMismatch("\{err}")
        }
      }
      let mut s = 0.0
      for v in data {
        s = s + @math.exp(v - m)
      }
      @moonvec.from_doubles([m + @math.ln(s)], [], dtype=nd.dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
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
      let out_st = if out_sh.length() == 0 {
        []
      } else {
        row_major_strides(out_sh)
      }
      let out_n = prod(out_sh)
      let out = Array::make(out_n, 0.0)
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
        let mut m = -1.0e308
        for k = 0; k < dim; k = k + 1 {
          let v = data[base + k * in_st[ax]]
          if v > m {
            m = v
          }
        }
        let mut s = 0.0
        for k = 0; k < dim; k = k + 1 {
          s = s + @math.exp(data[base + k * in_st[ax]] - m)
        }
        out[oidx] = m + @math.ln(s)
      }
      @moonvec.from_doubles(out, out_sh, dtype=nd.dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
  }
}

///|
/// Overflow-free `log(sum(exp(x)))` reduction.
pub fn logsumexp(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(LogSumExp(axis~), [x])
}

///|
/// Overflow-free binary `log(exp(a) + exp(b))`.
pub fn logsumexp_pair(a : Tensor, b : Tensor) -> Tensor raise Refused {
  dispatch_prim(LogSumExpPair, [a, b])
}

///|
/// Differentiable product reduction over all elements or a single `axis`.
pub fn prod_reduce(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let sh = ins[0].shape()
      let data = nd_to_doubles(ins[0].to_ndarray())
      match axis {
        None => {
          let mut p = 1.0
          for v in data {
            p = p * v
          }
          (Tensor::scalar(p), [ins[0], Tensor::scalar(p)])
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
          let out = Array::make(out_n, 1.0)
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
            let mut p = 1.0
            for k = 0; k < dim; k = k + 1 {
              p = p * data[base + k * in_st[ax]]
            }
            out[oidx] = p
          }
          let y = Tensor::from_array(out, shape=out_sh, dtype=ins[0].dtype())
          (y, [ins[0], y])
        }
      }
    },
    (res, g) => {
      let sh = res[0].shape()
      let xd = nd_to_doubles(res[0].to_ndarray())
      let gd = nd_to_doubles(g.to_ndarray())
      let out = Array::make(xd.length(), 0.0)
      match axis {
        None =>
          for i = 0; i < xd.length(); i = i + 1 {
            let mut p = 1.0
            for j = 0; j < xd.length(); j = j + 1 {
              if j != i {
                p = p * xd[j]
              }
            }
            out[i] = gd[0] * p
          }
        Some(a) => {
          let ax = norm_axis(a, sh.length())
          let dim = sh[ax]
          let in_st = row_major_strides(sh)
          let out_sh : Array[Int32] = []
          for i = 0; i < sh.length(); i = i + 1 {
            if i != ax {
              out_sh.push(sh[i])
            }
          }
          let out_st = if out_sh.is_empty() {
            []
          } else {
            row_major_strides(out_sh)
          }
          let out_n = prod(out_sh)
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
            for k = 0; k < dim; k = k + 1 {
              let mut p = 1.0
              for j = 0; j < dim; j = j + 1 {
                if j != k {
                  p = p * xd[base + j * in_st[ax]]
                }
              }
              out[base + k * in_st[ax]] = gd[oidx] * p
            }
          }
        }
      }
      [Tensor::from_array(out, shape=sh, dtype=res[0].dtype())]
    },
    [x],
  )
}

///|
/// Variance reduction along optional `axis` with optional Bessel correction `ddof`.
pub fn var_axis(
  x : Tensor,
  axis? : Int32,
  ddof~ : Int32 = 0,
) -> Tensor raise Refused {
  let mu = x.mean(axis?)
  let mu_b = match axis {
    None => mu
    Some(a) => {
      let sh = x.shape()
      let ax = norm_axis(a, sh.length())
      let ksh = sh.copy()
      ksh[ax] = 1
      mu.reshape(ksh).broadcast_to(sh)
    }
  }
  let diff = x - mu_b
  let sq = diff * diff
  if ddof == 0 {
    sq.mean(axis?)
  } else {
    let n = match axis {
      None => x.size()
      Some(a) => x.shape()[norm_axis(a, x.ndim())]
    }
    let denom = (n - ddof).to_double()
    if denom <= 0.0 {
      raise InvalidArgument("ddof must be smaller than reduced dimension")
    }
    sq.sum(axis?) / Tensor::scalar(denom)
  }
}

///|
/// Standard deviation reduction along optional `axis`.
pub fn std_axis(
  x : Tensor,
  axis? : Int32,
  ddof~ : Int32 = 0,
) -> Tensor raise Refused {
  (var_axis(x, axis?, ddof~) + Tensor::scalar(1.0e-15)).sqrt()
}

///|
/// Differentiable L2 norm along optional `axis`.
pub fn l2_norm(
  x : Tensor,
  axis? : Int32,
  eps~ : Double = 1.0e-12,
) -> Tensor raise Refused {
  ((x * x).sum(axis?) + Tensor::scalar(eps)).sqrt()
}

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

///|
/// Index of maximum value along `axis` (non-differentiable integer tensor).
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
