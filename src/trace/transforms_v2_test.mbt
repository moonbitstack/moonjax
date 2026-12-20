///|
fn fd_grad_1d(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  eps~ : Double = 1.0e-6,
) -> Array[Double] raise @spec.Refused {
  let xd = x.to_doubles()
  let sh = x.shape()
  let out : Array[Double] = []
  for i = 0; i < xd.length(); i = i + 1 {
    let xp = xd.copy()
    let xm = xd.copy()
    xp[i] = xp[i] + eps
    xm[i] = xm[i] - eps
    let yp = f(@spec.Tensor::from_array(xp, shape=sh)).item()
    let ym = f(@spec.Tensor::from_array(xm, shape=sh)).item()
    out.push((yp - ym) / (2.0 * eps))
  }
  out
}

///|
fn assert_close_arr(
  got : Array[Double],
  want : Array[Double],
  tol~ : Double = 1.0e-5,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    assert_true(diff < tol)
  }
}

///|
test "extended DTypes round-trip mapping" {
  let dts : Array[@spec.DType] = [
    F64,
    F32,
    F16,
    Bf16,
    F8E4M3,
    F8E5M2,
    I32,
    Bool,
    C64,
    C128,
  ]
  for dt in dts {
    assert_eq(@spec.DType::from_vec(dt.to_vec()), dt)
  }
}

///|
test "slicing, concat, stack, pad, split, gather, and scatter_add JVP/VJP" {
  let x = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0], shape=[5])
  assert_true((x[2].item() - 3.0).abs() < 1.0e-12)
  assert_close_arr(x[1:4].to_doubles(), [2.0, 3.0, 4.0])

  let idx = [1, 3, 1]
  let g_loss = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let w = @spec.Tensor::from_array([2.0, 3.0, 5.0], shape=[3])
    (@spec.gather(z, idx) * w).sum()
  }
  let g_got = @trace.grad(g_loss, x).to_doubles()
  assert_close_arr(g_got, [0.0, 7.0, 0.0, 3.0, 0.0], tol=1.0e-10)
  assert_close_arr(g_got, fd_grad_1d(g_loss, x), tol=1.0e-5)

  let u = @spec.Tensor::from_array([1.5, -2.0, 4.0], shape=[3])
  let s_loss = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let base = @spec.Tensor::zeros([5])
    let w = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0], shape=[5])
    (@spec.scatter_add(base, z, idx) * w).sum()
  }
  let s_got = @trace.grad(s_loss, u).to_doubles()
  assert_close_arr(s_got, [2.0, 4.0, 2.0], tol=1.0e-10)
  assert_close_arr(s_got, fd_grad_1d(s_loss, u), tol=1.0e-5)

  let p_loss = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let p = @spec.pad(z, before=1, after=2, axis=0, value=0.5)
    (p * p).sum()
  }
  assert_close_arr(
    @trace.grad(p_loss, u).to_doubles(),
    fd_grad_1d(p_loss, u),
    tol=1.0e-5,
  )

  let parts = @spec.split(
    @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[4]),
    sections=2,
  )
  assert_eq(parts.length(), 2)
  assert_close_arr(@spec.concat(parts).to_doubles(), [1.0, 2.0, 3.0, 4.0])
  assert_eq(@spec.stack(parts).shape(), [2, 2])
}

///|
test "conv1d, conv2d, reduce_window, and einsum JVP/VJP match finite differences" {
  let x1 = @spec.Tensor::from_array([1.0, 2.0, -1.0, 3.0, 0.5], shape=[1, 1, 5])
  let w1 = @spec.Tensor::from_array([0.4, -0.7, 1.2], shape=[1, 1, 3])
  let f1x = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let y = @spec.conv1d_general(
      z,
      w1,
      stride=1,
      padding=1,
      dilation=1,
      groups=1,
    )
    (y * y).sum()
  }
  assert_close_arr(
    @trace.grad(f1x, x1).to_doubles(),
    fd_grad_1d(f1x, x1),
    tol=1.0e-5,
  )
  let f1w = fn(k : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let y = @spec.conv1d_general(
      x1,
      k,
      stride=1,
      padding=1,
      dilation=1,
      groups=1,
    )
    (y * y).sum()
  }
  assert_close_arr(
    @trace.grad(f1w, w1).to_doubles(),
    fd_grad_1d(f1w, w1),
    tol=1.0e-5,
  )

  let x2 = @spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    shape=[1, 1, 3, 3],
  )
  let w2 = @spec.Tensor::from_array([0.5, -1.0, 0.2, 0.8], shape=[1, 1, 2, 2])
  let f2x = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let y = @spec.conv2d_general(z, w2)
    (y * y).sum()
  }
  assert_close_arr(
    @trace.grad(f2x, x2).to_doubles(),
    fd_grad_1d(f2x, x2),
    tol=1.0e-5,
  )

  let rv = @spec.Tensor::from_array([1.0, 5.0, 2.0, 4.0, 3.0], shape=[5])
  let f_max = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    @spec.reduce_window_1d(z, kind=Max, window=3, stride=1).sum()
  }
  assert_close_arr(
    @trace.grad(f_max, rv).to_doubles(),
    [0.0, 2.0, 0.0, 1.0, 0.0],
    tol=1.0e-10,
  )
  let f_avg = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    @spec.reduce_window_1d(z, kind=Avg, window=2, stride=1).sum()
  }
  assert_close_arr(
    @trace.grad(f_avg, rv).to_doubles(),
    fd_grad_1d(f_avg, rv),
    tol=1.0e-5,
  )

  let a = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let b = @spec.Tensor::from_array([0.5, -1.0, 2.0, 1.5], shape=[2, 2])
  let f_ein = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    @spec.einsum("ij,jk->ik", [z, b]).sum()
  }
  assert_close_arr(
    @trace.grad(f_ein, a).to_doubles(),
    fd_grad_1d(f_ein, a),
    tol=1.0e-5,
  )
}

///|
test "closure custom_vjp surrogate gradient and custom_jvp" {
  let step_surrogate = fn(
    x : @spec.Tensor,
  ) -> @spec.Tensor raise @spec.Refused {
    @spec.custom_vjp(
      ins => {
        let z = ins[0]
        let out = z.to_doubles().map(fn(v) { if v > 0.0 { 1.0 } else { 0.0 } })
        (@spec.Tensor::from_array(out, shape=z.shape()), [z])
      },
      (res, g) => {
        let z = res[0]
        let s = z.sigmoid()
        [g * s * (@spec.Tensor::scalar(1.0) - s)]
      },
      [x],
    )
  }
  let x = @spec.Tensor::from_array([-1.0, 0.0, 1.0], shape=[3])
  let g = @trace.grad(z => step_surrogate(z).sum(), x).to_doubles()
  assert_true((g[1] - 0.25).abs() < 1.0e-10)
  assert_true(g[0] > 0.1 && g[2] > 0.1)

  let cj = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    @spec.custom_jvp(
      ins => ins[0] * ins[0],
      (ps, ts) => (ps[0] * ps[0], @spec.Tensor::scalar(2.0) * ps[0] * ts[0]),
      [z],
    )
  }
  let (yp, yt) = @trace.jvp(
    cj,
    @spec.Tensor::scalar(3.0),
    @spec.Tensor::scalar(1.0),
  )
  assert_true((yp.item() - 9.0).abs() < 1.0e-10)
  assert_true((yt.item() - 6.0).abs() < 1.0e-10)
}

///|
test "egraph saturation stabilizes softplus and logsumexp at x = 1000.0" {
  let j_sp = @trace.make_jaxpr(
    ins => [(@spec.Tensor::scalar(1.0) + ins[0].exp()).log()],
    [@spec.ShapedArray::new([])],
  )
  let opt_sp = j_sp.optimize_egraph()
  let y_sp = @ir.eval_jaxpr(opt_sp, [@spec.Tensor::scalar(1000.0)])[0].item()
  assert_true(
    !y_sp.is_nan() && !y_sp.is_inf() && (y_sp - 1000.0).abs() < 1.0e-9,
  )
  let g_sp = @trace.grad(
    z => @ir.eval_jaxpr(opt_sp, [z])[0],
    @spec.Tensor::scalar(1000.0),
  ).item()
  assert_true(!g_sp.is_nan() && (g_sp - 1.0).abs() < 1.0e-9)

  let j_lse = @trace.make_jaxpr(ins => [(ins[0].exp() + ins[1].exp()).log()], [
    @spec.ShapedArray::new([]),
    @spec.ShapedArray::new([]),
  ])
  let opt_lse = j_lse.optimize_egraph()
  let y_lse = @ir.eval_jaxpr(opt_lse, [
    @spec.Tensor::scalar(1000.0),
    @spec.Tensor::scalar(1001.0),
  ])[0].item()
  let want = 1000.0 + @math.ln(1.0 + @math.exp(1.0))
  assert_true(
    !y_lse.is_nan() && !y_lse.is_inf() && (y_lse - want).abs() < 1.0e-9,
  )
}

///|
test "hvp, vmap_axes, vmap2, associative_scan, and implicit fixed_point" {
  let x = @spec.Tensor::from_array([1.5, -0.5, 2.0], shape=[3])
  let v = @spec.Tensor::from_array([0.3, 1.2, -0.7], shape=[3])
  let rosen = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    (z * z * z).sum() + z[0] * z[1] * @spec.Tensor::scalar(2.0)
  }
  let h = @trace.hessian(rosen, x)
  let hv_ref = h.matmul(v.reshape([3, 1])).reshape([3]).to_doubles()
  let hv_got = @trace.hvp(rosen, x, v).to_doubles()
  assert_close_arr(hv_got, hv_ref, tol=1.0e-6)

  let mat = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[
    2, 3,
  ])
  let vm = @trace.vmap_axes(row => row * row, mat, in_axis=1, out_axis=1)
  assert_eq(vm.shape(), [2, 3])
  assert_close_arr(vm.to_doubles(), [1.0, 4.0, 9.0, 16.0, 25.0, 36.0])

  let bias = @spec.Tensor::scalar(10.0)
  let vm2 = @trace.vmap2((r, b) => r + b, mat, bias, in_axes=(Some(0), None))
  assert_close_arr(vm2.to_doubles(), [11.0, 12.0, 13.0, 14.0, 15.0, 16.0])

  let xs = [
    @spec.Tensor::scalar(1.0),
    @spec.Tensor::scalar(2.0),
    @spec.Tensor::scalar(3.0),
    @spec.Tensor::scalar(4.0),
  ]
  let scanned = @trace.associative_scan((a, b) => a + b, xs)
  assert_close_arr(scanned.map(fn(t) { t.item() catch { _ => 0.0 } }), [
    1.0, 3.0, 6.0, 10.0,
  ])
  let scan_grad = @trace.grad(
    z => {
      let arr = [z[0], z[1], z[2], z[3]]
      let out = @trace.associative_scan((a, b) => a * b, arr)
      out[3]
    },
    @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[4]),
  ).to_doubles()
  assert_close_arr(scan_grad, [24.0, 12.0, 8.0, 6.0], tol=1.0e-10)

  let fp_loss = fn(p : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let z = @trace.fixed_point(
      (cur, param) => cur * @spec.Tensor::scalar(0.5) + param,
      @spec.Tensor::zeros([2]),
      p,
    )
    (z * z).sum()
  }
  let p = @spec.Tensor::from_array([1.0, -2.0], shape=[2])
  let g_imp = @trace.grad(fp_loss, p).to_doubles()
  assert_close_arr(g_imp, [8.0, -16.0], tol=1.0e-5)
}

///|
test "cholesky, solve_triangular, svd_values, and rfft/irfft JVP/VJP" {
  let spd = @spec.Tensor::from_array([4.0, 1.0, 1.0, 3.0], shape=[2, 2])
  let f_chol = fn(a : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let l = @spec.cholesky(a)
    (l * l).sum()
  }
  let l_got = @spec.cholesky(spd)
  let recon = l_got.matmul(l_got.transpose()).to_doubles()
  assert_close_arr(recon, [4.0, 1.0, 1.0, 3.0], tol=1.0e-10)
  let d = @spec.Tensor::from_array([0.2, 0.1, 0.1, 0.3], shape=[2, 2])
  let (_, jvp_c) = @trace.jvp(f_chol, spd, d)
  let g_c = @trace.grad(f_chol, spd).to_doubles()
  let dd = d.to_doubles()
  let mut vjp_dot = 0.0
  for i = 0; i < 4; i = i + 1 {
    vjp_dot = vjp_dot + g_c[i] * dd[i]
  }
  assert_true((jvp_c.item() - vjp_dot).abs() < 1.0e-6)

  let low = @spec.Tensor::from_array([2.0, 0.0, 1.0, 3.0], shape=[2, 2])
  let rhs = @spec.Tensor::from_array([4.0, 5.0], shape=[2, 1])
  let f_tri = fn(b : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    (@spec.solve_triangular(low, b, lower=true) *
    @spec.Tensor::from_array([1.0, 2.0], shape=[2, 1])).sum()
  }
  assert_close_arr(
    @trace.grad(f_tri, rhs).to_doubles(),
    fd_grad_1d(f_tri, rhs),
    tol=1.0e-5,
  )

  let mat = @spec.Tensor::from_array([3.0, 1.0, 0.0, 2.0], shape=[2, 2])
  let f_svd = fn(a : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let s = @spec.svd_values(a)
    (s * s).sum()
  }
  assert_close_arr(
    @trace.grad(f_svd, mat).to_doubles(),
    fd_grad_1d(f_svd, mat),
    tol=1.0e-5,
  )

  let sig = @spec.Tensor::from_array([1.0, -2.0, 0.5, 3.0], shape=[4])
  let f_rfft = fn(x : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let spec = @spec.rfft(x)
    (spec * spec).sum()
  }
  assert_close_arr(
    @trace.grad(f_rfft, sig).to_doubles(),
    fd_grad_1d(f_rfft, sig),
    tol=1.0e-5,
  )
  let spec_rt = @spec.irfft(@spec.rfft(sig), n=4)
  assert_close_arr(spec_rt.to_doubles(), [1.0, -2.0, 0.5, 3.0], tol=1.0e-10)
}
