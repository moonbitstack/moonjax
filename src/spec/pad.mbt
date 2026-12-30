// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Boundary extension mode for padding operators.
#derive(Eq, @debug.Debug)
pub(all) enum PadMode {
  Constant(Double)
  Reflect
  Edge
}

///|
/// Evaluates a slice along `axis`.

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
/// Differentiable padding supporting `Constant`, `Reflect`, and `Edge` boundary modes.
pub fn pad_mode(
  x : Tensor,
  before~ : Int32,
  after~ : Int32,
  mode~ : PadMode = Constant(0.0),
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  if before < 0 || after < 0 {
    raise InvalidArgument("pad widths must be non-negative")
  }
  match mode {
    Constant(value) => pad(x, before~, after~, axis~, value~)
    Edge => {
      let sh = x.shape()
      let ax = norm_axis(axis, sh.length())
      let dim = sh[ax]
      let idxs : Array[Int32] = []
      for _i = 0; _i < before; _i = _i + 1 {
        idxs.push(0)
      }
      for i = 0; i < dim; i = i + 1 {
        idxs.push(i)
      }
      for _i = 0; _i < after; _i = _i + 1 {
        idxs.push(dim - 1)
      }
      gather(x, idxs, axis=ax)
    }
    Reflect => {
      let sh = x.shape()
      let ax = norm_axis(axis, sh.length())
      let dim = sh[ax]
      if dim <= 1 {
        return pad_mode(x, before~, after~, mode=Edge, axis=ax)
      }
      let idxs : Array[Int32] = []
      for i = before; i > 0; i = i - 1 {
        let m = i % (2 * (dim - 1))
        let r = if m < dim { m } else { 2 * (dim - 1) - m }
        idxs.push(r)
      }
      for i = 0; i < dim; i = i + 1 {
        idxs.push(i)
      }
      for i = 1; i <= after; i = i + 1 {
        let pos = dim - 1 + i
        let m = pos % (2 * (dim - 1))
        let r = if m < dim { m } else { 2 * (dim - 1) - m }
        idxs.push(r)
      }
      gather(x, idxs, axis=ax)
    }
  }
}

///|
