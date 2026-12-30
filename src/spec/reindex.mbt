// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Declarative affine coordinate map for static `moontile` lowering of `reindex` / `reindex_reduce`.
#derive(Eq, @debug.Debug)
pub(all) struct AffineIndex {
  out_shape : Array[Int32]
  coeffs : Array[Array[Int32]]
  offsets : Array[Int32]
}

///|
/// Evaluates the affine index expression at output coordinate `oc`.
pub fn AffineIndex::eval(
  self : AffineIndex,
  oc : ArrayView[Int32],
) -> Array[Int32] {
  let out : Array[Int32] = []
  for r = 0; r < self.coeffs.length(); r = r + 1 {
    let mut acc = self.offsets[r]
    let row = self.coeffs[r]
    for c = 0; c < row.length() && c < oc.length(); c = c + 1 {
      acc = acc + row[c] * oc[c]
    }
    out.push(acc)
  }
  out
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
