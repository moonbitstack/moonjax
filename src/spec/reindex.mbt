// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Computes valid 1D convolution output length.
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
/// General 1D convolution with stride, padding, dilation, and groups.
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
/// General 2D convolution with stride, padding, dilation, and groups.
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
/// 1D sliding-window reduction (`Max`, `Avg`, or `Sum`).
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
/// Jittor-style differentiable spatial `reindex` meta-operator.
pub fn reindex(
  x : Tensor,
  out_shape : Array[Int32],
  index_fn : (Array[Int32]) -> Array[Int32]?,
) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let ish = ins[0].shape()
      let xd = nd_to_doubles(ins[0].to_ndarray())
      let ist = row_major_strides(ish)
      let ost = row_major_strides(out_shape)
      let on = prod(out_shape)
      let out = Array::make(on, 0.0)
      let src_map = Array::make(on, -1.0)
      for oidx = 0; oidx < on; oidx = oidx + 1 {
        let mut rem = oidx
        let oc = Array::make(out_shape.length(), 0)
        for d = 0; d < out_shape.length(); d = d + 1 {
          oc[d] = rem / ost[d]
          rem = rem % ost[d]
        }
        match index_fn(oc) {
          Some(ic) => {
            let mut ok = ic.length() == ish.length()
            let mut flat = 0
            if ok {
              for d = 0; d < ish.length(); d = d + 1 {
                if ic[d] < 0 || ic[d] >= ish[d] {
                  ok = false
                  break
                }
                flat = flat + ic[d] * ist[d]
              }
            }
            if ok {
              out[oidx] = xd[flat]
              src_map[oidx] = flat.to_double()
            }
          }
          None => ()
        }
      }
      (
        Tensor::from_array(out, shape=out_shape, dtype=ins[0].dtype()),
        [Tensor::from_array(src_map, shape=[on])],
      )
    },
    (res, g) => {
      let ish = x.shape()
      let gd = nd_to_doubles(g.to_ndarray())
      let sm = nd_to_doubles(res[0].to_ndarray())
      let gx = Array::make(prod(ish), 0.0)
      for i = 0; i < sm.length(); i = i + 1 {
        let src = sm[i].to_int()
        if src >= 0 {
          gx[src] = gx[src] + gd[i]
        }
      }
      [Tensor::from_array(gx, shape=ish, dtype=x.dtype())]
    },
    [x],
  )
}

///|
/// Jittor-style differentiable `reindex_reduce` (sum scattering from input coords to `out_shape`).
pub fn reindex_reduce(
  x : Tensor,
  out_shape : Array[Int32],
  target_fn : (Array[Int32]) -> Array[Int32]?,
) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let ish = ins[0].shape()
      let xd = nd_to_doubles(ins[0].to_ndarray())
      let ist = row_major_strides(ish)
      let ost = row_major_strides(out_shape)
      let in_n = prod(ish)
      let on = prod(out_shape)
      let out = Array::make(on, 0.0)
      let dst_map = Array::make(in_n, -1.0)
      for iidx = 0; iidx < in_n; iidx = iidx + 1 {
        let mut rem = iidx
        let ic = Array::make(ish.length(), 0)
        for d = 0; d < ish.length(); d = d + 1 {
          ic[d] = rem / ist[d]
          rem = rem % ist[d]
        }
        match target_fn(ic) {
          Some(oc) => {
            let mut ok = oc.length() == out_shape.length()
            let mut flat = 0
            if ok {
              for d = 0; d < out_shape.length(); d = d + 1 {
                if oc[d] < 0 || oc[d] >= out_shape[d] {
                  ok = false
                  break
                }
                flat = flat + oc[d] * ost[d]
              }
            }
            if ok {
              out[flat] = out[flat] + xd[iidx]
              dst_map[iidx] = flat.to_double()
            }
          }
          None => ()
        }
      }
      (
        Tensor::from_array(out, shape=out_shape, dtype=ins[0].dtype()),
        [Tensor::from_array(dst_map, shape=[in_n])],
      )
    },
    (res, g) => {
      let ish = x.shape()
      let gd = nd_to_doubles(g.to_ndarray())
      let dm = nd_to_doubles(res[0].to_ndarray())
      let gx = Array::make(prod(ish), 0.0)
      for i = 0; i < dm.length(); i = i + 1 {
        let dst = dm[i].to_int()
        if dst >= 0 {
          gx[i] = gd[dst]
        }
      }
      [Tensor::from_array(gx, shape=ish, dtype=x.dtype())]
    },
    [x],
  )
}

///|
/// Differentiable 2D bilinear `grid_sample` (`input: [N, C, H, W]`, `grid: [N, H_out, W_out, 2]` in `[-1, 1]`).
/// Produces exact gradients with respect to both `input` and `grid` coordinates.
pub fn grid_sample(input : Tensor, grid : Tensor) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let ish = ins[0].shape()
      let gsh = ins[1].shape()
      if ish.length() != 4 ||
        gsh.length() != 4 ||
        gsh[3] != 2 ||
        ish[0] != gsh[0] {
        raise ShapeMismatch("grid_sample expects [N,C,H,W] and [N,Ho,Wo,2]")
      }
      let (n, c, h, w) = (ish[0], ish[1], ish[2], ish[3])
      let (ho, wo) = (gsh[1], gsh[2])
      let xd = nd_to_doubles(ins[0].to_ndarray())
      let gd = nd_to_doubles(ins[1].to_ndarray())
      let out = Array::make(n * c * ho * wo, 0.0)
      for b = 0; b < n; b = b + 1 {
        for oh = 0; oh < ho; oh = oh + 1 {
          for ow = 0; ow < wo; ow = ow + 1 {
            let gi = ((b * ho + oh) * wo + ow) * 2
            let gx = (gd[gi] + 1.0) * 0.5 * (w - 1).to_double()
            let gy = (gd[gi + 1] + 1.0) * 0.5 * (h - 1).to_double()
            let x0 = gx.floor().to_int()
            let y0 = gy.floor().to_int()
            let x1 = x0 + 1
            let y1 = y0 + 1
            let fx = gx - x0.to_double()
            let fy = gy - y0.to_double()
            for ch = 0; ch < c; ch = ch + 1 {
              let base = (b * c + ch) * h * w
              let v00 = if y0 >= 0 && y0 < h && x0 >= 0 && x0 < w {
                xd[base + y0 * w + x0]
              } else {
                0.0
              }
              let v01 = if y0 >= 0 && y0 < h && x1 >= 0 && x1 < w {
                xd[base + y0 * w + x1]
              } else {
                0.0
              }
              let v10 = if y1 >= 0 && y1 < h && x0 >= 0 && x0 < w {
                xd[base + y1 * w + x0]
              } else {
                0.0
              }
              let v11 = if y1 >= 0 && y1 < h && x1 >= 0 && x1 < w {
                xd[base + y1 * w + x1]
              } else {
                0.0
              }
              let val = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
                fy * ((1.0 - fx) * v10 + fx * v11)
              out[((b * c + ch) * ho + oh) * wo + ow] = val
            }
          }
        }
      }
      (
        Tensor::from_array(out, shape=[n, c, ho, wo], dtype=ins[0].dtype()),
        [ins[0], ins[1]],
      )
    },
    (res, grad_out) => {
      let ish = res[0].shape()
      let gsh = res[1].shape()
      let (n, c, h, w) = (ish[0], ish[1], ish[2], ish[3])
      let (ho, wo) = (gsh[1], gsh[2])
      let xd = nd_to_doubles(res[0].to_ndarray())
      let gd = nd_to_doubles(res[1].to_ndarray())
      let go = nd_to_doubles(grad_out.to_ndarray())
      let dx = Array::make(n * c * h * w, 0.0)
      let dg = Array::make(n * ho * wo * 2, 0.0)
      let sx = 0.5 * (w - 1).to_double()
      let sy = 0.5 * (h - 1).to_double()
      for b = 0; b < n; b = b + 1 {
        for oh = 0; oh < ho; oh = oh + 1 {
          for ow = 0; ow < wo; ow = ow + 1 {
            let gi = ((b * ho + oh) * wo + ow) * 2
            let gx = (gd[gi] + 1.0) * sx
            let gy = (gd[gi + 1] + 1.0) * sy
            let x0 = gx.floor().to_int()
            let y0 = gy.floor().to_int()
            let x1 = x0 + 1
            let y1 = y0 + 1
            let fx = gx - x0.to_double()
            let fy = gy - y0.to_double()
            let mut dgx = 0.0
            let mut dgy = 0.0
            for ch = 0; ch < c; ch = ch + 1 {
              let gval = go[((b * c + ch) * ho + oh) * wo + ow]
              let base = (b * c + ch) * h * w
              let v00 = if y0 >= 0 && y0 < h && x0 >= 0 && x0 < w {
                dx[base + y0 * w + x0] = dx[base + y0 * w + x0] +
                  gval * (1.0 - fy) * (1.0 - fx)
                xd[base + y0 * w + x0]
              } else {
                0.0
              }
              let v01 = if y0 >= 0 && y0 < h && x1 >= 0 && x1 < w {
                dx[base + y0 * w + x1] = dx[base + y0 * w + x1] +
                  gval * (1.0 - fy) * fx
                xd[base + y0 * w + x1]
              } else {
                0.0
              }
              let v10 = if y1 >= 0 && y1 < h && x0 >= 0 && x0 < w {
                dx[base + y1 * w + x0] = dx[base + y1 * w + x0] +
                  gval * fy * (1.0 - fx)
                xd[base + y1 * w + x0]
              } else {
                0.0
              }
              let v11 = if y1 >= 0 && y1 < h && x1 >= 0 && x1 < w {
                dx[base + y1 * w + x1] = dx[base + y1 * w + x1] + gval * fy * fx
                xd[base + y1 * w + x1]
              } else {
                0.0
              }
              dgx = dgx +
                gval * ((1.0 - fy) * (v01 - v00) + fy * (v11 - v10)) * sx
              dgy = dgy +
                gval * ((1.0 - fx) * (v10 - v00) + fx * (v11 - v01)) * sy
            }
            dg[gi] = dgx
            dg[gi + 1] = dgy
          }
        }
      }
      [
        Tensor::from_array(dx, shape=ish, dtype=res[0].dtype()),
        Tensor::from_array(dg, shape=gsh, dtype=res[1].dtype()),
      ]
    },
    [input, grid],
  )
}

///|
/// Differentiable 2D transposed convolution (`input: [N, C_in, H, W]`, `weight: [C_in, C_out, KH, KW]`).
pub fn conv_transpose2d(
  input : Tensor,
  weight : Tensor,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
) -> Tensor raise Refused {
  custom_vjp(
    ins => {
      let xsh = ins[0].shape()
      let wsh = ins[1].shape()
      if xsh.length() != 4 || wsh.length() != 4 || xsh[1] != wsh[0] {
        raise ShapeMismatch(
          "conv_transpose2d expects [N,Ci,H,W] and [Ci,Co,KH,KW]",
        )
      }
      let (n, ci, hi, wi) = (xsh[0], xsh[1], xsh[2], xsh[3])
      let (co, kh, kw) = (wsh[1], wsh[2], wsh[3])
      let ho = (hi - 1) * stride - 2 * padding + kh
      let wo = (wi - 1) * stride - 2 * padding + kw
      let xd = nd_to_doubles(ins[0].to_ndarray())
      let wd = nd_to_doubles(ins[1].to_ndarray())
      let out = Array::make(n * co * ho * wo, 0.0)
      for b = 0; b < n; b = b + 1 {
        for ic = 0; ic < ci; ic = ic + 1 {
          for ih = 0; ih < hi; ih = ih + 1 {
            for iw = 0; iw < wi; iw = iw + 1 {
              let xv = xd[((b * ci + ic) * hi + ih) * wi + iw]
              for oc = 0; oc < co; oc = oc + 1 {
                for r = 0; r < kh; r = r + 1 {
                  let oh = ih * stride - padding + r
                  if oh >= 0 && oh < ho {
                    for s = 0; s < kw; s = s + 1 {
                      let ow = iw * stride - padding + s
                      if ow >= 0 && ow < wo {
                        let wi_idx = ((ic * co + oc) * kh + r) * kw + s
                        let oi_idx = ((b * co + oc) * ho + oh) * wo + ow
                        out[oi_idx] = out[oi_idx] + xv * wd[wi_idx]
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      (
        Tensor::from_array(out, shape=[n, co, ho, wo], dtype=ins[0].dtype()),
        [ins[0], ins[1]],
      )
    },
    (res, grad_out) => {
      let xsh = res[0].shape()
      let wsh = res[1].shape()
      let (n, ci, hi, wi) = (xsh[0], xsh[1], xsh[2], xsh[3])
      let (co, kh, kw) = (wsh[1], wsh[2], wsh[3])
      let ho = (hi - 1) * stride - 2 * padding + kh
      let wo = (wi - 1) * stride - 2 * padding + kw
      let xd = nd_to_doubles(res[0].to_ndarray())
      let wd = nd_to_doubles(res[1].to_ndarray())
      let go = nd_to_doubles(grad_out.to_ndarray())
      let dx = Array::make(n * ci * hi * wi, 0.0)
      let dw = Array::make(ci * co * kh * kw, 0.0)
      for b = 0; b < n; b = b + 1 {
        for ic = 0; ic < ci; ic = ic + 1 {
          for ih = 0; ih < hi; ih = ih + 1 {
            for iw = 0; iw < wi; iw = iw + 1 {
              let xi_idx = ((b * ci + ic) * hi + ih) * wi + iw
              let xv = xd[xi_idx]
              let mut acc_x = 0.0
              for oc = 0; oc < co; oc = oc + 1 {
                for r = 0; r < kh; r = r + 1 {
                  let oh = ih * stride - padding + r
                  if oh >= 0 && oh < ho {
                    for s = 0; s < kw; s = s + 1 {
                      let ow = iw * stride - padding + s
                      if ow >= 0 && ow < wo {
                        let wi_idx = ((ic * co + oc) * kh + r) * kw + s
                        let gv = go[((b * co + oc) * ho + oh) * wo + ow]
                        acc_x = acc_x + gv * wd[wi_idx]
                        dw[wi_idx] = dw[wi_idx] + gv * xv
                      }
                    }
                  }
                }
              }
              dx[xi_idx] = acc_x
            }
          }
        }
      }
      [
        Tensor::from_array(dx, shape=xsh, dtype=res[0].dtype()),
        Tensor::from_array(dw, shape=wsh, dtype=res[1].dtype()),
      ]
    },
    [input, weight],
  )
}

///|
/// Unfolds sliding 1D patches `[..., L_out, window]` from the trailing axis.
pub fn unfold(
  x : Tensor,
  window~ : Int32,
  stride~ : Int32 = 1,
) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.is_empty() {
    raise RankMismatch("unfold expects at least 1D tensor")
  }
  let l_in = sh[sh.length() - 1]
  let l_out = conv1d_out_len(l_in, window, stride, 0, 1)
  let cols : Array[Tensor] = []
  for i = 0; i < l_out; i = i + 1 {
    cols.push(x.slice_axis(start=i * stride, end=i * stride + window, axis=-1))
  }
  stack(cols, axis=sh.length() - 1)
}
