///|
pub struct CustomVjpEntry {
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused
}

///|
pub struct CustomJvpEntry {
  fwd : (Array[Tensor]) -> Tensor raise Refused
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused
}

///|
let custom_vjp_entries : Array[CustomVjpEntry] = []

///|
let custom_jvp_entries : Array[CustomJvpEntry] = []

///|
pub fn lookup_custom_vjp(id : Int32) -> CustomVjpEntry raise Refused {
  if id < 0 || id >= custom_vjp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_vjp id \{id}")
  }
  custom_vjp_entries[id]
}

///|
pub fn lookup_custom_jvp(id : Int32) -> CustomJvpEntry raise Refused {
  if id < 0 || id >= custom_jvp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_jvp id \{id}")
  }
  custom_jvp_entries[id]
}

///|
/// Closure-based custom reverse-mode differentiation rule (composable with `grad`/`vjp`/`Tape`).
pub fn custom_vjp(
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused,
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_vjp_entries.length()
  custom_vjp_entries.push({ fwd, bwd, })
  dispatch_prim(CustomVjp(id~), inputs)
}

///|
/// Closure-based custom forward-mode differentiation rule (composable with `jvp`/`jacfwd`).
pub fn custom_jvp(
  fwd : (Array[Tensor]) -> Tensor raise Refused,
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_jvp_entries.length()
  custom_jvp_entries.push({ fwd, jvp_fn, })
  dispatch_prim(CustomJvp(id~), inputs)
}

///|
fn prod(shape : Array[Int32]) -> Int32 {
  let mut p = 1
  for d in shape {
    p = p * d
  }
  p
}

///|
fn norm_axis(axis : Int32, ndim : Int32) -> Int32 raise Refused {
  let a = if axis < 0 { axis + ndim } else { axis }
  if a < 0 || a >= ndim {
    raise InvalidAxis("axis \{axis} out of range for ndim \{ndim}")
  }
  a
}

///|
fn row_major_strides(shape : Array[Int32]) -> Array[Int32] {
  let n = shape.length()
  let s = Array::make(n, 1)
  let mut i = n - 2
  while i >= 0 {
    s[i] = s[i + 1] * shape[i + 1]
    i = i - 1
  }
  s
}

///|
fn nd_to_doubles(nd : @moonvec.NDArray) -> Array[Double] raise Refused {
  nd.to_doubles() catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
fn stable_softplus_f64(x : Double) -> Double {
  if x > 20.0 {
    x
  } else if x < -20.0 {
    @math.exp(x)
  } else {
    @math.ln(1.0 + @math.exp(x))
  }
}

///|
fn stable_logsumexp_pair_f64(a : Double, b : Double) -> Double {
  let m = if a > b { a } else { b }
  if m.is_inf() {
    return m
  }
  m + @math.ln(@math.exp(a - m) + @math.exp(b - m))
}

///|
fn stable_log1p_f64(x : Double) -> Double {
  if x.abs() < 1.0e-5 {
    x - 0.5 * x * x + x * x * x / 3.0 - x * x * x * x / 4.0
  } else {
    @math.ln(1.0 + x)
  }
}

///|
fn stable_expm1_f64(x : Double) -> Double {
  if x.abs() < 1.0e-5 {
    x + 0.5 * x * x + x * x * x / 6.0 + x * x * x * x / 24.0
  } else {
    @math.exp(x) - 1.0
  }
}

///|
pub fn conv1d_out_len(
  in_len : Int32,
  kernel : Int32,
  stride : Int32,
  padding : Int32,
  dilation : Int32,
) -> Int32 raise Refused {
  if stride <= 0 || dilation <= 0 || padding < 0 || kernel <= 0 {
    raise InvalidArgument("invalid conv1d hyperparameters")
  }
  let eff_k = dilation * (kernel - 1) + 1
  let num = in_len + 2 * padding - eff_k
  if num < 0 {
    raise ShapeMismatch("conv1d kernel larger than padded input")
  }
  num / stride + 1
}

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
fn eval_conv1d(
  x : @moonvec.NDArray,
  w : @moonvec.NDArray,
  stride : Int32,
  padding : Int32,
  dilation : Int32,
  groups : Int32,
) -> @moonvec.NDArray raise Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  if xsh.length() != 3 || wsh.length() != 3 {
    raise RankMismatch("conv1d expects x:[B,C_in,L] and w:[C_out,C_in/G,K]")
  }
  let (b, c_in, l_in) = (xsh[0], xsh[1], xsh[2])
  let (c_out, c_in_g, k) = (wsh[0], wsh[1], wsh[2])
  if groups <= 0 || c_in != c_in_g * groups || c_out % groups != 0 {
    raise ShapeMismatch("conv1d groups mismatch")
  }
  let l_out = conv1d_out_len(l_in, k, stride, padding, dilation)
  let xd = nd_to_doubles(x)
  let wd = nd_to_doubles(w)
  let out = Array::make(b * c_out * l_out, 0.0)
  let c_out_g = c_out / groups
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let g = oc / c_out_g
      for ol = 0; ol < l_out; ol = ol + 1 {
        let mut acc = 0.0
        for ic = 0; ic < c_in_g; ic = ic + 1 {
          let x_ch = g * c_in_g + ic
          for ki = 0; ki < k; ki = ki + 1 {
            let il = ol * stride - padding + ki * dilation
            if il >= 0 && il < l_in {
              acc = acc +
                xd[(n * c_in + x_ch) * l_in + il] *
                wd[(oc * c_in_g + ic) * k + ki]
            }
          }
        }
        out[(n * c_out + oc) * l_out + ol] = acc
      }
    }
  }
  @moonvec.from_doubles(out, [b, c_out, l_out], dtype=x.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
fn eval_conv2d(
  x : @moonvec.NDArray,
  w : @moonvec.NDArray,
  stride_h : Int32,
  stride_w : Int32,
  pad_h : Int32,
  pad_w : Int32,
  dil_h : Int32,
  dil_w : Int32,
  groups : Int32,
) -> @moonvec.NDArray raise Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  if xsh.length() != 4 || wsh.length() != 4 {
    raise RankMismatch(
      "conv2d expects x:[B,C_in,H,W] and w:[C_out,C_in/G,KH,KW]",
    )
  }
  let (b, c_in, h_in, w_in) = (xsh[0], xsh[1], xsh[2], xsh[3])
  let (c_out, c_in_g, kh, kw) = (wsh[0], wsh[1], wsh[2], wsh[3])
  if groups <= 0 || c_in != c_in_g * groups || c_out % groups != 0 {
    raise ShapeMismatch("conv2d groups mismatch")
  }
  let h_out = conv1d_out_len(h_in, kh, stride_h, pad_h, dil_h)
  let w_out = conv1d_out_len(w_in, kw, stride_w, pad_w, dil_w)
  let xd = nd_to_doubles(x)
  let wd = nd_to_doubles(w)
  let out = Array::make(b * c_out * h_out * w_out, 0.0)
  let c_out_g = c_out / groups
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let g = oc / c_out_g
      for oh = 0; oh < h_out; oh = oh + 1 {
        for ow = 0; ow < w_out; ow = ow + 1 {
          let mut acc = 0.0
          for ic = 0; ic < c_in_g; ic = ic + 1 {
            let x_ch = g * c_in_g + ic
            for kih = 0; kih < kh; kih = kih + 1 {
              let ih = oh * stride_h - pad_h + kih * dil_h
              if ih >= 0 && ih < h_in {
                for kiw = 0; kiw < kw; kiw = kiw + 1 {
                  let iw = ow * stride_w - pad_w + kiw * dil_w
                  if iw >= 0 && iw < w_in {
                    acc = acc +
                      xd[((n * c_in + x_ch) * h_in + ih) * w_in + iw] *
                      wd[((oc * c_in_g + ic) * kh + kih) * kw + kiw]
                  }
                }
              }
            }
          }
          out[((n * c_out + oc) * h_out + oh) * w_out + ow] = acc
        }
      }
    }
  }
  @moonvec.from_doubles(out, [b, c_out, h_out, w_out], dtype=x.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
fn eval_reduce_window_1d(
  x : @moonvec.NDArray,
  kind : WindowKind,
  window : Int32,
  stride : Int32,
  padding : Int32,
) -> @moonvec.NDArray raise Refused {
  let sh = x.shape()
  if sh.length() == 0 {
    raise RankMismatch("reduce_window requires at least 1D tensor")
  }
  let l_in = sh[sh.length() - 1]
  let l_out = conv1d_out_len(l_in, window, stride, padding, 1)
  let outer = prod(sh) / l_in
  let data = nd_to_doubles(x)
  let out = Array::make(outer * l_out, 0.0)
  for o = 0; o < outer; o = o + 1 {
    for ol = 0; ol < l_out; ol = ol + 1 {
      let mut acc = match kind {
        Max => -1.0e308
        Avg | Sum => 0.0
      }
      let mut cnt = 0
      for ki = 0; ki < window; ki = ki + 1 {
        let il = ol * stride - padding + ki
        if il >= 0 && il < l_in {
          let v = data[o * l_in + il]
          match kind {
            Max => if v > acc { acc = v }
            Avg | Sum => acc = acc + v
          }
          cnt = cnt + 1
        }
      }
      out[o * l_out + ol] = match kind {
        Max => if cnt == 0 { 0.0 } else { acc }
        Sum => acc
        Avg => if cnt == 0 { 0.0 } else { acc / cnt.to_double() }
      }
    }
  }
  let out_sh = sh.copy()
  out_sh[out_sh.length() - 1] = l_out
  @moonvec.from_doubles(out, out_sh, dtype=x.dtype()) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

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
fn eval_rfft_nd(nd : @moonvec.NDArray) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  if sh.length() != 1 {
    raise RankMismatch("rfft expects 1D real tensor")
  }
  let cs = @fft.rfft(nd_to_doubles(nd))
  let out : Array[Double] = Array(capacity=cs.length() * 2)
  for c in cs {
    out.push(c.re)
    out.push(c.im)
  }
  @moonvec.from_doubles(out, [cs.length(), 2], dtype=@moonvec.F64) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
fn eval_irfft_nd(
  nd : @moonvec.NDArray,
  n : Int32,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  if sh.length() != 2 || sh[1] != 2 {
    raise RankMismatch("irfft expects [K, 2] (re, im) tensor")
  }
  let d = nd_to_doubles(nd)
  let cs : Array[@moonnum.Complex] = Array::makei(sh[0], fn(i) {
    @moonnum.Complex::{ re: d[i * 2], im: d[i * 2 + 1], }
  })
  let out = @fft.irfft(cs, n~)
  @moonvec.from_doubles(out, [out.length()], dtype=@moonvec.F64) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
pub fn eval_eager_ext(
  op : PrimOp,
  nds : Array[@moonvec.NDArray],
) -> Tensor raise Refused {
  let res : @moonvec.NDArray = match op {
    Cast(dt) =>
      @moonvec.astype(nds[0], dtype=dt.to_vec()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Slice(start~, end~, axis~) => eval_slice(nds[0], start, end, axis)
    Concat(axis~) =>
      @moonvec.concatenate(nds, axis~) catch {
        err => raise ShapeMismatch("\{err}")
      }
    Pad(before~, after~, axis~, value~) =>
      eval_pad(nds[0], before, after, axis, value)
    Gather(indices~, axis~) => eval_gather(nds[0], indices, axis)
    ScatterAdd(indices~, axis~, target_dim~) =>
      eval_scatter_add(nds[0], nds[1], indices, axis, target_dim)
    Conv1d(stride~, padding~, dilation~, groups~) =>
      eval_conv1d(nds[0], nds[1], stride, padding, dilation, groups)
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) =>
      eval_conv2d(
        nds[0],
        nds[1],
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
      )
    ReduceWindow(kind~, window~, stride~, padding~) =>
      eval_reduce_window_1d(nds[0], kind, window, stride, padding)
    Einsum(spec~) =>
      @moonvec.einsum(spec[:], nds) catch {
        err => raise ShapeMismatch("\{err}")
      }
    LogSumExp(axis~) => eval_logsumexp(nds[0], axis)
    LogSumExpPair => {
      let a = nd_to_doubles(nds[0])
      let b = nd_to_doubles(nds[1])
      let sh = @moonvec.broadcast_shape(nds[0].shape(), nds[1].shape()) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let out = Array::makei(prod(sh), fn(i) {
        stable_logsumexp_pair_f64(a[i % a.length()], b[i % b.length()])
      })
      @moonvec.from_doubles(out, sh, dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Softplus => {
      let d = nd_to_doubles(nds[0]).map(stable_softplus_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Log1p => {
      let d = nd_to_doubles(nds[0]).map(stable_log1p_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Expm1 => {
      let d = nd_to_doubles(nds[0]).map(stable_expm1_f64)
      @moonvec.from_doubles(d, nds[0].shape(), dtype=nds[0].dtype()) catch {
        err => raise ShapeMismatch("\{err}")
      }
    }
    Cholesky =>
      @linalg.cholesky(nds[0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
    SolveTriangular(lower~, trans~) =>
      @linalg.solve_triangular(nds[0], nds[1], lower~, trans~) catch {
        err => raise ShapeMismatch("\{err}")
      }
    SvdValues => {
      let (_, s, _) = @linalg.svd(nds[0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
      s
    }
    Rfft => eval_rfft_nd(nds[0])
    Irfft(n~) => eval_irfft_nd(nds[0], n)
    CustomVjp(id~) => {
      let entry = lookup_custom_vjp(id)
      let ts = nds.map(fn(a) { Eager(a) })
      return (entry.fwd)(ts).0
    }
    CustomJvp(id~) => {
      let entry = lookup_custom_jvp(id)
      let ts = nds.map(fn(a) { Eager(a) })
      return (entry.fwd)(ts)
    }
    _ => raise UnsupportedPrimitive("unhandled extended primitive")
  }
  Eager(res)
}

///|
pub fn infer_aval_ext(
  op : PrimOp,
  args : Array[Tensor],
) -> ShapedArray raise Refused {
  match op {
    Cast(dt) => ShapedArray::new(args[0].shape(), dtype=dt)
    Slice(start~, end~, axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      let dim = sh[ax]
      let s = if start < 0 { 0 } else if start > dim { dim } else { start }
      let e = if end < s { s } else if end > dim { dim } else { end }
      sh[ax] = e - s
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Concat(axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      let mut total = 0
      for a in args {
        total = total + a.shape()[ax]
      }
      sh[ax] = total
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Pad(before~, after~, axis~, ..) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      sh[ax] = sh[ax] + before + after
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Gather(indices~, axis~) => {
      let sh = args[0].shape()
      let ax = norm_axis(axis, sh.length())
      sh[ax] = indices.length()
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    ScatterAdd(..) => args[0].aval()
    Conv1d(stride~, padding~, dilation~, ..) => {
      let xsh = args[0].shape()
      let wsh = args[1].shape()
      let l_out = conv1d_out_len(xsh[2], wsh[2], stride, padding, dilation)
      ShapedArray::new([xsh[0], wsh[0], l_out], dtype=args[0].dtype())
    }
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, ..) => {
      let xsh = args[0].shape()
      let wsh = args[1].shape()
      let h_out = conv1d_out_len(xsh[2], wsh[2], stride_h, pad_h, dil_h)
      let w_out = conv1d_out_len(xsh[3], wsh[3], stride_w, pad_w, dil_w)
      ShapedArray::new([xsh[0], wsh[0], h_out, w_out], dtype=args[0].dtype())
    }
    ReduceWindow(window~, stride~, padding~, ..) => {
      let sh = args[0].shape()
      sh[sh.length() - 1] = conv1d_out_len(
        sh[sh.length() - 1],
        window,
        stride,
        padding,
        1,
      )
      ShapedArray::new(sh, dtype=args[0].dtype())
    }
    Einsum(spec~) => {
      let nds = args.map(fn(a) {
        @moonvec.zeros(a.shape(), dtype=a.dtype().to_vec()) catch {
          _ => abort("einsum shape inference error")
        }
      })
      let out = @moonvec.einsum(spec[:], nds) catch {
        err => raise ShapeMismatch("\{err}")
      }
      ShapedArray::new(out.shape(), dtype=args[0].dtype())
    }
    LogSumExp(axis~) =>
      match axis {
        None => ShapedArray::new([], dtype=args[0].dtype())
        Some(a) => {
          let sh = args[0].shape()
          let ax = norm_axis(a, sh.length())
          let out : Array[Int32] = []
          for i = 0; i < sh.length(); i = i + 1 {
            if i != ax {
              out.push(sh[i])
            }
          }
          ShapedArray::new(out, dtype=args[0].dtype())
        }
      }
    LogSumExpPair => args[0].aval().broadcast_with(args[1].aval())
    Softplus | Log1p | Expm1 | Cholesky => args[0].aval()
    SolveTriangular(..) => args[1].aval()
    SvdValues => {
      let sh = args[0].shape()
      let m = if sh[0] < sh[1] { sh[0] } else { sh[1] }
      ShapedArray::new([m], dtype=args[0].dtype())
    }
    Rfft => ShapedArray::new([args[0].shape()[0] / 2 + 1, 2], dtype=F64)
    Irfft(n~) => ShapedArray::new([n], dtype=F64)
    CustomVjp(id~) => {
      let entry = lookup_custom_vjp(id)
      let eargs = args.map(fn(a) {
        Tensor::zeros(a.shape(), dtype=a.dtype()) catch {
          _ => a
        }
      })
      (entry.fwd)(eargs).0.aval()
    }
    CustomJvp(id~) => {
      let entry = lookup_custom_jvp(id)
      let eargs = args.map(fn(a) {
        Tensor::zeros(a.shape(), dtype=a.dtype()) catch {
          _ => a
        }
      })
      (entry.fwd)(eargs).aval()
    }
    _ => args[0].aval()
  }
}

///|
pub fn Tensor::cast(self : Tensor, dtype~ : DType) -> Tensor raise Refused {
  dispatch_prim(Cast(dtype), [self])
}

///|
pub fn Tensor::slice_axis(
  self : Tensor,
  start~ : Int32,
  end~ : Int32,
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(Slice(start~, end~, axis~), [self])
}

///|
#alias("_[_:_]")
pub fn Tensor::slice_view(
  self : Tensor,
  start? : Int32,
  end? : Int32,
) -> Tensor raise Refused {
  let dim = self.shape()[0]
  let s = start.unwrap_or(0)
  let e = end.unwrap_or(dim)
  self.slice_axis(start=s, end=e, axis=0)
}

///|
#alias("_[_]")
pub fn Tensor::at_axis0(self : Tensor, idx : Int32) -> Tensor raise Refused {
  let sh = self.shape()
  if sh.length() == 0 {
    raise RankMismatch("cannot index scalar tensor")
  }
  let ix = if idx < 0 { idx + sh[0] } else { idx }
  let sliced = self.slice_axis(start=ix, end=ix + 1, axis=0)
  let out_sh = sh[1:].to_owned()
  sliced.reshape(out_sh)
}

///|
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
pub fn gather(
  x : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(Gather(indices~, axis~), [x])
}

///|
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
pub fn conv1d_general(
  x : Tensor,
  w : Tensor,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
  dilation~ : Int32 = 1,
  groups~ : Int32 = 1,
) -> Tensor raise Refused {
  dispatch_prim(Conv1d(stride~, padding~, dilation~, groups~), [x, w])
}

///|
pub fn conv2d_general(
  x : Tensor,
  w : Tensor,
  stride_h~ : Int32 = 1,
  stride_w~ : Int32 = 1,
  pad_h~ : Int32 = 0,
  pad_w~ : Int32 = 0,
  dil_h~ : Int32 = 1,
  dil_w~ : Int32 = 1,
  groups~ : Int32 = 1,
) -> Tensor raise Refused {
  dispatch_prim(
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~),
    [x, w],
  )
}

///|
pub fn reduce_window_1d(
  x : Tensor,
  kind~ : WindowKind,
  window~ : Int32,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
) -> Tensor raise Refused {
  dispatch_prim(ReduceWindow(kind~, window~, stride~, padding~), [x])
}

///|
pub fn einsum(spec : String, tensors : Array[Tensor]) -> Tensor raise Refused {
  dispatch_prim(Einsum(spec~), tensors)
}

///|
pub fn logsumexp(x : Tensor, axis? : Int32) -> Tensor raise Refused {
  dispatch_prim(LogSumExp(axis~), [x])
}

///|
pub fn logsumexp_pair(a : Tensor, b : Tensor) -> Tensor raise Refused {
  dispatch_prim(LogSumExpPair, [a, b])
}

///|
pub fn softplus(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Softplus, [x])
}

///|
pub fn log1p(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Log1p, [x])
}

///|
pub fn expm1(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Expm1, [x])
}

///|
pub fn cholesky(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Cholesky, [x])
}

///|
pub fn solve_triangular(
  a : Tensor,
  b : Tensor,
  lower~ : Bool = true,
  trans~ : Bool = false,
) -> Tensor raise Refused {
  dispatch_prim(SolveTriangular(lower~, trans~), [a, b])
}

///|
pub fn svd_values(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(SvdValues, [x])
}

///|
pub fn rfft(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Rfft, [x])
}

///|
pub fn irfft(x : Tensor, n~ : Int32) -> Tensor raise Refused {
  dispatch_prim(Irfft(n~), [x])
}

///|
pub impl Pytree for Map[String, Tensor] with fn flatten(self) {
  let keys : Array[String] = []
  for k in self.keys() {
    keys.push(k)
  }
  keys.sort()
  let leaves : Array[Tensor] = []
  let children : Array[TreeDef] = []
  for k in keys {
    leaves.push(self[k])
    children.push(Leaf)
  }
  (leaves, Node(kind="map", keys~, children~))
}

///|
pub impl Pytree for Map[String, Tensor] with fn unflatten(def, leaves) {
  match def {
    Node(kind="map", keys~, children~) => {
      if keys.length() != children.length() || leaves.length() != keys.length() {
        raise InvalidArgument("map pytree leaf count mismatch")
      }
      let out : Map[String, Tensor] = Map([])
      for i = 0; i < keys.length(); i = i + 1 {
        out[keys[i]] = leaves[i]
      }
      out
    }
    _ => raise InvalidArgument("expected map TreeDef")
  }
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn flatten(
  self,
) {
  let (la, da) = A::flatten(self.0)
  let (lb, db) = B::flatten(self.1)
  let (lc, dc) = C::flatten(self.2)
  let out : Array[Tensor] = []
  for x in la {
    out.push(x)
  }
  for x in lb {
    out.push(x)
  }
  for x in lc {
    out.push(x)
  }
  (out, Node(kind="tuple3", keys=[], children=[da, db, dc]))
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn unflatten(
  def,
  leaves,
) {
  match def {
    Node(kind="tuple3", children~, ..) => {
      if children.length() != 3 {
        raise InvalidArgument("expected 3 children in tuple3")
      }
      let na = count_leaves(children[0])
      let nb = count_leaves(children[1])
      let a = A::unflatten(children[0], leaves[:na])
      let b = B::unflatten(children[1], leaves[na:na + nb])
      let c = C::unflatten(children[2], leaves[na + nb:])
      (a, b, c)
    }
    _ => raise InvalidArgument("expected tuple3 TreeDef")
  }
}
