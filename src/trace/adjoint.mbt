// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn vjp_prim_ext(
  op : @spec.PrimOp,
  inputs : Array[@spec.Tensor],
  output : @spec.Tensor,
  cotangent : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  match op {
    @spec.Cast(_) => [cotangent.cast(dtype=inputs[0].dtype())]
    @spec.Slice(start~, end~, axis~) => {
      let sh = inputs[0].shape()
      let ax = norm_ax(axis, sh.length())
      let after = sh[ax] - end
      [
        @spec.pad(
          cotangent,
          before=if start < 0 { 0 } else { start },
          after=if after < 0 { 0 } else { after },
          axis=ax,
          value=0.0,
        ),
      ]
    }
    @spec.Concat(axis~) => {
      let ax = norm_ax(axis, inputs[0].ndim())
      let grads : Array[@spec.Tensor] = []
      let mut offset = 0
      for inp in inputs {
        let len = inp.shape()[ax]
        grads.push(
          cotangent.slice_axis(start=offset, end=offset + len, axis=ax),
        )
        offset = offset + len
      }
      grads
    }
    @spec.Pad(before~, axis~, ..) => {
      let ax = norm_ax(axis, inputs[0].ndim())
      [
        cotangent.slice_axis(
          start=before,
          end=before + inputs[0].shape()[ax],
          axis=ax,
        ),
      ]
    }
    @spec.Gather(indices~, axis~) =>
      [
        @spec.scatter_add(
          same_shape_zeros(inputs[0]),
          cotangent,
          indices,
          axis~,
        ),
      ]
    @spec.ScatterAdd(indices~, axis~, ..) =>
      [cotangent, @spec.gather(cotangent, indices, axis~)]
    @spec.Conv1d(stride~, padding~, dilation~, groups~) => {
      let (dx, dw) = conv1d_vjp(
        inputs[0],
        inputs[1],
        cotangent,
        stride,
        padding,
        dilation,
        groups,
      )
      [dx, dw]
    }
    @spec.Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) => {
      let (dx, dw) = conv2d_vjp(
        inputs[0],
        inputs[1],
        cotangent,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
      )
      [dx, dw]
    }
    @spec.ReduceWindow(kind~, window~, stride~, padding~) =>
      [reduce_window_vjp(inputs[0], cotangent, kind, window, stride, padding)]
    @spec.Einsum(spec~) => einsum_vjp(spec, inputs, cotangent)
    @spec.LogSumExp(axis~) => {
      let y_exp = output.reshape(keep_dim_shape(inputs[0].shape(), axis))
      let g_exp = cotangent.reshape(keep_dim_shape(inputs[0].shape(), axis))
      [g_exp * (inputs[0] - y_exp).exp()]
    }
    @spec.LogSumExpPair =>
      [
        unbroadcast_to(
          cotangent * (inputs[0] - output).exp(),
          inputs[0].shape(),
        ),
        unbroadcast_to(
          cotangent * (inputs[1] - output).exp(),
          inputs[1].shape(),
        ),
      ]
    @spec.Softplus => [cotangent * inputs[0].sigmoid()]
    @spec.Log1p => [cotangent / (@spec.Tensor::scalar(1.0) + inputs[0])]
    @spec.Expm1 => [cotangent * inputs[0].exp()]
    @spec.Cholesky => {
      let l_nd = output.to_ndarray()
      let n = output.shape()[0]
      let ld = output.to_doubles()
      let lbar = cotangent.to_doubles()
      let p = phi_tril(mat_mul_d(mat_tr_d(ld, n, n), n, n, lbar, n), n)
      let s = Array::make(n * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          s[i * n + j] = p[i * n + j] + p[j * n + i]
        }
      }
      let s_nd = @moonvec.from_doubles(s, [n, n]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let u1 = solve_tri_nd(l_nd, s_nd, true, true)
      let u1_t = @moonvec.transpose(u1, axes=[1, 0]) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let u2_t = solve_tri_nd(l_nd, u1_t, true, true)
      let da = mat_tr_d(
        u2_t.to_doubles() catch {
          err => raise @spec.ShapeMismatch("\{err}")
        },
        n,
        n,
      ).map(fn(v) { 0.5 * v })
      [@spec.Tensor::from_array(da, shape=[n, n])]
    }
    @spec.SolveTriangular(lower~, trans~) => {
      let db = @spec.Eager(
        solve_tri_nd(
          inputs[0].to_ndarray(),
          cotangent.to_ndarray(),
          lower,
          !trans,
        ),
      )
      let n = inputs[0].shape()[0]
      let da_full = if trans {
        -output.matmul(db.transpose())
      } else {
        -db.matmul(output.transpose())
      }
      [
        @spec.Tensor::from_array(mask_tri(da_full.to_doubles(), n, lower), shape=[
          n, n,
        ]),
        db,
      ]
    }
    @spec.SvdValues => {
      let (u, _, vt) = @linalg.svd(inputs[0].to_ndarray()) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let (m, n) = (inputs[0].shape()[0], inputs[0].shape()[1])
      let k = if m < n { m } else { n }
      let ud = u.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let vtd = vt.to_doubles() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let gd = cotangent.to_doubles()
      let da = Array::make(m * n, 0.0)
      for i = 0; i < m; i = i + 1 {
        for j = 0; j < n; j = j + 1 {
          let mut acc = 0.0
          for r = 0; r < k; r = r + 1 {
            acc = acc + ud[i * m + r] * gd[r] * vtd[r * n + j]
          }
          da[i * n + j] = acc
        }
      }
      [@spec.Tensor::from_array(da, shape=[m, n])]
    }
    @spec.Rfft => [rfft_vjp(cotangent, inputs[0].shape()[0])]
    @spec.Irfft(n~) => [irfft_vjp(cotangent, inputs[0].shape()[0], n)]
    _ => raise @spec.UnsupportedPrimitive("unhandled vjp primitive")
  }
}

///|
/// Reverse-mode vector-Jacobian product returning `(output, pullback)`.
