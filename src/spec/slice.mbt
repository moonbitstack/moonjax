// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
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
/// Differentiable strided slice along `axis` supporting positive and negative `step`.
/// When `end` is omitted: slices to `dim` for `step > 0` or through index `0` for `step < 0`.
pub fn slice_step(
  x : Tensor,
  start~ : Int32,
  end? : Int32,
  step~ : Int32 = 1,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if step == 0 {
    raise InvalidArgument("slice_step step must be non-zero")
  }
  let sh = x.shape()
  let ax = norm_axis(axis, sh.length())
  let dim = sh[ax]
  let idxs : Array[Int32] = []
  if step > 0 {
    let s = if start < 0 {
      let p = start + dim
      if p < 0 {
        0
      } else {
        p
      }
    } else if start > dim {
      dim
    } else {
      start
    }
    let e = match end {
      None => dim
      Some(ev) =>
        if ev < 0 {
          let p = ev + dim
          if p < 0 {
            0
          } else {
            p
          }
        } else if ev > dim {
          dim
        } else {
          ev
        }
    }
    let mut i = s
    while i < e {
      idxs.push(i)
      i = i + step
    }
  } else {
    let s = if start < 0 { start + dim } else { start }
    let e = match end {
      None => -1
      Some(ev) => if ev < 0 { ev + dim } else { ev }
    }
    let mut i = if s >= dim { dim - 1 } else { s }
    while i > e && i >= 0 {
      idxs.push(i)
      i = i + step
    }
  }
  gather(x, idxs, axis=ax)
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
