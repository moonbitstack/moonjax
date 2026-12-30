// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn jvp_prim_ext(
  op : @spec.PrimOp,
  primals : Array[@spec.Tensor],
  tangents : Array[@spec.Tensor],
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  match op {
    @spec.Cast(dt) => (primals[0].cast(dtype=dt), tangents[0].cast(dtype=dt))
    @spec.Slice(start~, end~, axis~) =>
      (
        primals[0].slice_axis(start~, end~, axis~),
        tangents[0].slice_axis(start~, end~, axis~),
      )
    @spec.Concat(axis~) =>
      (@spec.concat(primals, axis~), @spec.concat(tangents, axis~))
    @spec.Pad(before~, after~, axis~, value~) =>
      (
        @spec.pad(primals[0], before~, after~, axis~, value~),
        @spec.pad(tangents[0], before~, after~, axis~, value=0.0),
      )
    @spec.Gather(indices~, axis~) =>
      (
        @spec.gather(primals[0], indices, axis~),
        @spec.gather(tangents[0], indices, axis~),
      )
    @spec.ScatterAdd(indices~, axis~, target_dim~) => {
      let _ = target_dim
      (
        @spec.scatter_add(primals[0], primals[1], indices, axis~),
        @spec.scatter_add(tangents[0], tangents[1], indices, axis~),
      )
    }
    @spec.Conv1d(stride~, padding~, dilation~, groups~) => {
      let y = @spec.conv1d_general(
        primals[0],
        primals[1],
        stride~,
        padding~,
        dilation~,
        groups~,
      )
      let dy = @spec.conv1d_general(
          tangents[0],
          primals[1],
          stride~,
          padding~,
          dilation~,
          groups~,
        ) +
        @spec.conv1d_general(
          primals[0],
          tangents[1],
          stride~,
          padding~,
          dilation~,
          groups~,
        )
      (y, dy)
    }
    @spec.Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) => {
      let y = @spec.conv2d_general(
        primals[0],
        primals[1],
        stride_h~,
        stride_w~,
        pad_h~,
        pad_w~,
        dil_h~,
        dil_w~,
        groups~,
      )
      let dy = @spec.conv2d_general(
          tangents[0],
          primals[1],
          stride_h~,
          stride_w~,
          pad_h~,
          pad_w~,
          dil_h~,
          dil_w~,
          groups~,
        ) +
        @spec.conv2d_general(
          primals[0],
          tangents[1],
          stride_h~,
          stride_w~,
          pad_h~,
          pad_w~,
          dil_h~,
          dil_w~,
          groups~,
        )
      (y, dy)
    }
    @spec.ReduceWindow(kind~, window~, stride~, padding~) => {
      let y = @spec.reduce_window_1d(
        primals[0],
        kind~,
        window~,
        stride~,
        padding~,
      )
      match kind {
        @spec.Sum | @spec.Avg => {
          let dy = @spec.reduce_window_1d(
            tangents[0],
            kind~,
            window~,
            stride~,
            padding~,
          )
          (y, dy)
        }
        @spec.Max => {
          let xsh = primals[0].shape()
          let l_in = xsh[xsh.length() - 1]
          let l_out = y.shape()[y.ndim() - 1]
          let outer = prod_i32(xsh) / l_in
          let xd = primals[0].to_doubles()
          let td = tangents[0].to_doubles()
          let out = Array::make(outer * l_out, 0.0)
          for o = 0; o < outer; o = o + 1 {
            for ol = 0; ol < l_out; ol = ol + 1 {
              let mut bv = -1.0e308
              let mut bi = -1
              for ki = 0; ki < window; ki = ki + 1 {
                let il = ol * stride - padding + ki
                if il >= 0 && il < l_in && xd[o * l_in + il] > bv {
                  bv = xd[o * l_in + il]
                  bi = il
                }
              }
              if bi >= 0 {
                out[o * l_out + ol] = td[o * l_in + bi]
              }
            }
          }
          (y, @spec.Tensor::from_array(out, shape=y.shape()))
        }
      }
    }
    @spec.Einsum(spec~) => {
      let y = @spec.einsum(spec, primals)
      let mut dy = same_shape_zeros(y)
      for i = 0; i < primals.length(); i = i + 1 {
        let args = primals.copy()
        args[i] = tangents[i]
        dy = dy + @spec.einsum(spec, args)
      }
      (y, dy)
    }
    @spec.LogSumExp(axis~) => {
      let y = @spec.logsumexp(primals[0], axis?)
      let y_exp = y.reshape(keep_dim_shape(primals[0].shape(), axis))
      let weights = (primals[0] - y_exp).exp()
      let dy = match axis {
        None => (weights * tangents[0]).sum()
        Some(a) => (weights * tangents[0]).sum(axis=a)
      }
      (y, dy)
    }
    @spec.LogSumExpPair => {
      let y = @spec.logsumexp_pair(primals[0], primals[1])
      let wa = (primals[0] - y).exp()
      let wb = (primals[1] - y).exp()
      (y, wa * tangents[0] + wb * tangents[1])
    }
    @spec.Softplus =>
      (@spec.softplus(primals[0]), primals[0].sigmoid() * tangents[0])
    @spec.Log1p =>
      (
        @spec.log1p(primals[0]),
        tangents[0] / (@spec.Tensor::scalar(1.0) + primals[0]),
      )
    @spec.Expm1 => (@spec.expm1(primals[0]), primals[0].exp() * tangents[0])
    @spec.Cholesky => {
      let l = @spec.cholesky(primals[0])
      let l_nd = l.to_ndarray()
      let da_nd = tangents[0].to_ndarray()
      let n = l.shape()[0]
      let t1 = solve_tri_nd(l_nd, da_nd, true, false)
      let t1_t = @moonvec.transpose(t1, axes=[1, 0]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let t2_t = solve_tri_nd(l_nd, t1_t, true, false)
      let x_arr = mat_tr_d(
        t2_t.to_doubles() catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
        n,
        n,
      )
      let dl = mat_mul_d(l.to_doubles(), n, n, phi_tril(x_arr, n), n)
      (l, @spec.Tensor::from_array(dl, shape=[n, n]))
    }
    @spec.SolveTriangular(lower~, trans~) => {
      let x = @spec.solve_triangular(primals[0], primals[1], lower~, trans~)
      let rhs = tangents[1] -
        (if trans {
          tangents[0].transpose().matmul(x)
        } else {
          tangents[0].matmul(x)
        })
      (x, @spec.solve_triangular(primals[0], rhs, lower~, trans~))
    }
    @spec.SvdValues => {
      let (u, s, vt) = @linalg.svd(primals[0].to_ndarray()) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let (m, n) = (primals[0].shape()[0], primals[0].shape()[1])
      let k = if m < n { m } else { n }
      let ud = u.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let vtd = vt.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let da = tangents[0].to_doubles()
      let ds = Array::make(k, 0.0)
      for r = 0; r < k; r = r + 1 {
        let mut acc = 0.0
        for i = 0; i < m; i = i + 1 {
          for j = 0; j < n; j = j + 1 {
            acc = acc + ud[i * m + r] * da[i * n + j] * vtd[r * n + j]
          }
        }
        ds[r] = acc
      }
      (@spec.Eager(s), @spec.Tensor::from_array(ds, shape=[k]))
    }
    @spec.Rfft => (@spec.rfft(primals[0]), @spec.rfft(tangents[0]))
    @spec.Irfft(n~) =>
      (@spec.irfft(primals[0], n~), @spec.irfft(tangents[0], n~))
    @spec.CustomVjp(_) =>
      raise @spec.UnsupportedPrimitive(
        "custom_vjp has no JVP rule; use custom_jvp or vjp",
      )
    @spec.CustomJvp(id~) =>
      (@spec.lookup_custom_jvp(id).jvp_fn)(primals, tangents)
    _ => raise @spec.UnsupportedPrimitive("unhandled jvp primitive")
  }
}

///|
