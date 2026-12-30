// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Forward-mode Jacobian `jacfwd(f, x)` for `x : [n]` -> `y : [m]`, returning `[m, n]`.
pub fn jacfwd(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let n = x.size()
  let cols : Array[Array[Double]] = []
  let mut m = 0
  for j = 0; j < n; j = j + 1 {
    let e_vals = Array::make(n, 0.0)
    e_vals[j] = 1.0
    let ej = @spec.Tensor::from_array(e_vals, shape=x.shape())
    let (_, dy) = jvp(f, x, ej)
    let dy_vals = dy.to_doubles()
    m = dy_vals.length()
    cols.push(dy_vals)
  }
  let out = Array::make(m * n, 0.0)
  for r = 0; r < m; r = r + 1 {
    for c = 0; c < n; c = c + 1 {
      out[r * n + c] = cols[c][r]
    }
  }
  @spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Reverse-mode Jacobian `jacrev(f, x)` for `x : [n]` -> `y : [m]`, returning `[m, n]`.
pub fn jacrev(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let n = x.size()
  let (y, pb) = vjp(f, x)
  let m = y.size()
  let out = Array::make(m * n, 0.0)
  for r = 0; r < m; r = r + 1 {
    let e_vals = Array::make(m, 0.0)
    e_vals[r] = 1.0
    let er = @spec.Tensor::from_array(e_vals, shape=y.shape())
    let row_g = pb(er).to_doubles()
    for c = 0; c < n; c = c + 1 {
      out[r * n + c] = row_g[c]
    }
  }
  @spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Exact second-order Hessian `hessian(f, x)` via `jacfwd(grad(f), x)`.
pub fn hessian(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  jacfwd(z => grad(f, z), x)
}

///|
/// Matrix-free Hessian-vector product `H(f)(x) @ v` via forward-over-reverse (`O(N)` memory).
pub fn hvp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  v : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  jvp(z => grad(f, z), x, v).1
}

///|
fn conv1d_vjp(
  x : @spec.Tensor,
  w : @spec.Tensor,
  g : @spec.Tensor,
  stride : Int32,
  padding : Int32,
  dilation : Int32,
  groups : Int32,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  let gsh = g.shape()
  let (b, c_in, l_in) = (xsh[0], xsh[1], xsh[2])
  let (c_out, c_in_g, k) = (wsh[0], wsh[1], wsh[2])
  let l_out = gsh[2]
  let c_out_g = c_out / groups
  let xd = x.to_doubles()
  let wd = w.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(b * c_in * l_in, 0.0)
  let dw = Array::make(c_out * c_in_g * k, 0.0)
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let grp = oc / c_out_g
      for ol = 0; ol < l_out; ol = ol + 1 {
        let gv = gd[(n * c_out + oc) * l_out + ol]
        for ic = 0; ic < c_in_g; ic = ic + 1 {
          let x_ch = grp * c_in_g + ic
          for ki = 0; ki < k; ki = ki + 1 {
            let il = ol * stride - padding + ki * dilation
            if il >= 0 && il < l_in {
              let x_idx = (n * c_in + x_ch) * l_in + il
              let w_idx = (oc * c_in_g + ic) * k + ki
              dx[x_idx] = dx[x_idx] + gv * wd[w_idx]
              dw[w_idx] = dw[w_idx] + gv * xd[x_idx]
            }
          }
        }
      }
    }
  }
  (
    @spec.Tensor::from_array(dx, shape=xsh),
    @spec.Tensor::from_array(dw, shape=wsh),
  )
}

///|
fn conv2d_vjp(
  x : @spec.Tensor,
  w : @spec.Tensor,
  g : @spec.Tensor,
  sh : Int32,
  sw : Int32,
  ph : Int32,
  pw : Int32,
  dh : Int32,
  dw_dil : Int32,
  groups : Int32,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let xsh = x.shape()
  let wsh = w.shape()
  let gsh = g.shape()
  let (b, c_in, h_in, w_in) = (xsh[0], xsh[1], xsh[2], xsh[3])
  let (c_out, c_in_g, kh, kw) = (wsh[0], wsh[1], wsh[2], wsh[3])
  let (h_out, w_out) = (gsh[2], gsh[3])
  let c_out_g = c_out / groups
  let xd = x.to_doubles()
  let wd = w.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(b * c_in * h_in * w_in, 0.0)
  let dw = Array::make(c_out * c_in_g * kh * kw, 0.0)
  for n = 0; n < b; n = n + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let grp = oc / c_out_g
      for oh = 0; oh < h_out; oh = oh + 1 {
        for ow = 0; ow < w_out; ow = ow + 1 {
          let gv = gd[((n * c_out + oc) * h_out + oh) * w_out + ow]
          for ic = 0; ic < c_in_g; ic = ic + 1 {
            let x_ch = grp * c_in_g + ic
            for kih = 0; kih < kh; kih = kih + 1 {
              let ih = oh * sh - ph + kih * dh
              if ih >= 0 && ih < h_in {
                for kiw = 0; kiw < kw; kiw = kiw + 1 {
                  let iw = ow * sw - pw + kiw * dw_dil
                  if iw >= 0 && iw < w_in {
                    let x_idx = ((n * c_in + x_ch) * h_in + ih) * w_in + iw
                    let w_idx = ((oc * c_in_g + ic) * kh + kih) * kw + kiw
                    dx[x_idx] = dx[x_idx] + gv * wd[w_idx]
                    dw[w_idx] = dw[w_idx] + gv * xd[x_idx]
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
    @spec.Tensor::from_array(dx, shape=xsh),
    @spec.Tensor::from_array(dw, shape=wsh),
  )
}

///|
fn reduce_window_vjp(
  x : @spec.Tensor,
  g : @spec.Tensor,
  kind : @spec.WindowKind,
  window : Int32,
  stride : Int32,
  padding : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let xsh = x.shape()
  let l_in = xsh[xsh.length() - 1]
  let l_out = g.shape()[g.ndim() - 1]
  let outer = prod_i32(xsh) / l_in
  let xd = x.to_doubles()
  let gd = g.to_doubles()
  let dx = Array::make(outer * l_in, 0.0)
  for o = 0; o < outer; o = o + 1 {
    for ol = 0; ol < l_out; ol = ol + 1 {
      let gv = gd[o * l_out + ol]
      match kind {
        @spec.Sum =>
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in {
              dx[o * l_in + il] = dx[o * l_in + il] + gv
            }
          }
        @spec.Avg => {
          let mut cnt = 0
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in {
              cnt = cnt + 1
            }
          }
          if cnt > 0 {
            let share = gv / cnt.to_double()
            for ki = 0; ki < window; ki = ki + 1 {
              let il = ol * stride - padding + ki
              if il >= 0 && il < l_in {
                dx[o * l_in + il] = dx[o * l_in + il] + share
              }
            }
          }
        }
        @spec.Max => {
          let mut best_v = -1.0e308
          let mut best_il = -1
          for ki = 0; ki < window; ki = ki + 1 {
            let il = ol * stride - padding + ki
            if il >= 0 && il < l_in && xd[o * l_in + il] > best_v {
              best_v = xd[o * l_in + il]
              best_il = il
            }
          }
          if best_il >= 0 {
            dx[o * l_in + best_il] = dx[o * l_in + best_il] + gv
          }
        }
      }
    }
  }
  @spec.Tensor::from_array(dx, shape=xsh)
}

///|
fn split_einsum_spec(
  spec : String,
) -> (Array[String], String) raise @spec.Refused {
  let parts = spec.split("->").to_array()
  if parts.length() != 2 {
    raise @spec.InvalidArgument(
      "einsum spec must contain explicit '->': \{spec}",
    )
  }
  (
    parts[0].split(",").map(fn(s) { s.to_owned() }).to_array(),
    parts[1].to_owned(),
  )
}

///|
fn einsum_vjp(
  spec : String,
  inputs : Array[@spec.Tensor],
  cotan : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  let (lhs, rhs) = split_einsum_spec(spec)
  let grads : Array[@spec.Tensor] = []
  for i = 0; i < inputs.length(); i = i + 1 {
    let new_lhs : Array[String] = []
    let new_ins : Array[@spec.Tensor] = []
    for j = 0; j < inputs.length(); j = j + 1 {
      if j != i {
        new_lhs.push(lhs[j])
        new_ins.push(inputs[j])
      }
    }
    if rhs.length() > 0 || new_ins.is_empty() {
      new_lhs.push(rhs)
      new_ins.push(cotan)
    } else {
      let adj_spec = new_lhs.join(",") + "->" + lhs[i]
      grads.push(@spec.einsum(adj_spec, new_ins) * cotan)
      continue
    }
    grads.push(@spec.einsum(new_lhs.join(",") + "->" + lhs[i], new_ins))
  }
  grads
}

///|
fn rfft_vjp(g : @spec.Tensor, n : Int32) -> @spec.Tensor raise @spec.Refused {
  let gd = g.to_doubles()
  let k_len = g.shape()[0]
  let pi2 = 2.0 * @math.PI / n.to_double()
  let dx = Array::make(n, 0.0)
  for t = 0; t < n; t = t + 1 {
    let mut s = 0.0
    for k = 0; k < k_len; k = k + 1 {
      let ang = pi2 * (k * t).to_double()
      s = s + gd[k * 2] * @math.cos(ang) - gd[k * 2 + 1] * @math.sin(ang)
    }
    dx[t] = s
  }
  @spec.Tensor::from_array(dx, shape=[n])
}

///|
fn irfft_vjp(
  g : @spec.Tensor,
  k_len : Int32,
  n : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let gd = g.to_doubles()
  let pi2 = 2.0 * @math.PI / n.to_double()
  let scale = 1.0 / n.to_double()
  let out = Array::make(k_len * 2, 0.0)
  for k = 0; k < k_len; k = k + 1 {
    let w = if k == 0 || (n % 2 == 0 && k == n / 2) { 1.0 } else { 2.0 }
    let mut re = 0.0
    let mut im = 0.0
    for t = 0; t < n; t = t + 1 {
      let ang = pi2 * (k * t).to_double()
      re = re + gd[t] * @math.cos(ang)
      im = im - gd[t] * @math.sin(ang)
    }
    out[k * 2] = w * scale * re
    out[k * 2 + 1] = w * scale * im
  }
  @spec.Tensor::from_array(out, shape=[k_len, 2])
}
