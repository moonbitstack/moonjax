// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "ocp_mx_dtype_and_error_classified" {
  assert_true(@spec.MxFp8E4M3.is_mx())
  assert_true(@spec.MxFp4E2M1.is_mx())
  assert_false(@spec.F32.is_mx())
  assert_true(@spec.MxFp8E4M3.to_mx_format() is Some(_))
  let err : @spec.Refused = @spec.ShapeMismatch("boom")
  assert_true(err.error_class().acceptable())
  assert_false(err.error_class().should_retry())
  let trace_err : @spec.Refused = @spec.TraceEscape("escaped")
  assert_true(trace_err.error_class().trips_breaker())
}

///|
test "var_ref_share_syncs_eager_and_linen_bridge" {
  let w = @tree.VarRef::new(@spec.Tensor::from_array([1.0, 2.0], shape=[2]))
  let w_alias = w.share()
  w.set(@spec.Tensor::from_array([5.0, 6.0], shape=[2]))
  assert_eq(w_alias.get().to_doubles(), [5.0, 6.0])

  let fv = @tree.linen_init(scope => {
    let _ = scope.param("embed", () => {
      @spec.Tensor::from_array([1.0, 2.0], shape=[2])
    })
    scope.tie("params", "head", "embed")
  })
  let refs = @tree.linen_to_nnx(fv)
  let (def, st) = @tree.split(refs)
  assert_eq(def.paths.length(), 2)
  assert_eq(st.length(), 1)
  let fv2 = @tree.nnx_to_linen(refs)
  assert_eq(fv2.entries().length(), 1)
}

///|
test "gather_nd_scatter_nd_and_slice_step" {
  let x = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let g = @spec.gather_nd(x, [[0, 1], [1, 0]])
  assert_eq(g.to_doubles(), [2.0, 3.0])
  let s = @spec.scatter_nd(
    @spec.Tensor::zeros([2, 2]),
    [[0, 0], [0, 0], [1, 1]],
    @spec.Tensor::from_array([1.0, 2.0, 5.0], shape=[3]),
  )
  assert_eq(s.to_doubles(), [3.0, 0.0, 0.0, 5.0])
  let v = @spec.Tensor::from_array([10.0, 20.0, 30.0, 40.0, 50.0], shape=[5])
  assert_eq(@spec.slice_step(v, start=4, step=-2).to_doubles(), [
    50.0, 30.0, 10.0,
  ])
}

///|
test "pad_mode_and_multi_axis_reduce" {
  let v = @spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  assert_eq(@spec.pad_mode(v, before=1, after=1, mode=Edge).to_doubles(), [
    1.0, 1.0, 2.0, 3.0, 3.0,
  ])
  assert_eq(@spec.pad_mode(v, before=1, after=1, mode=Reflect).to_doubles(), [
    2.0, 1.0, 2.0, 3.0, 2.0,
  ])
  let m = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let s = @spec.sum_axes(m, [0, 1], keepdims=true)
  assert_eq(s.shape(), [1, 1])
  assert_eq(s.to_doubles(), [10.0])
}

///|
test "lazy_fusion_and_moontile_kernel_lowering" {
  let x = @spec.Tensor::from_array([1.0, -2.0, 3.0, -4.0], shape=[4])
  let y = @spec.Tensor::from_array([1.0, 1.0, 1.0, 1.0], shape=[4])
  let (outs, kernels) = @ir.with_lazy_fusion(g => {
    let a = g.input(x)
    let b = g.input(y)
    let c = g.emit(@ir.Binary(@ir.Add), [a, b], x.aval())
    let d = g.emit(@ir.Unary(@ir.Relu), [c], x.aval())
    g.materialize([d])
  })
  assert_eq(outs[0].to_doubles(), [2.0, 0.0, 4.0, 0.0])
  assert_eq(kernels.length(), 2)
}

///|
test "threefry_prng_split_and_revolve_binomial" {
  let k = @trace.PrngKey::new(42UL)
  let kids = k.split(count=8)
  assert_eq(kids.length(), 8)
  assert_true(kids[0].seed != kids[1].seed)
  let folded = k.fold_in(99UL)
  assert_true(folded.seed != k.seed)
  let stages : Array[(@spec.Tensor) -> @spec.Tensor raise @spec.Refused] = []
  for _i = 0; _i < 6; _i = _i + 1 {
    stages.push(z => z * @spec.Tensor::scalar(2.0))
  }
  let x = @spec.Tensor::from_array([1.0, 3.0], shape=[2])
  let (y, pb, peak) = @trace.remat_binomial(stages, x, memory_budget=3)
  assert_eq(y.to_doubles(), [64.0, 192.0])
  let g = pb(@spec.Tensor::ones([2]))
  assert_eq(g.to_doubles(), [64.0, 64.0])
  assert_true(peak <= 3)
}

///|
test "optax_chain_adamw_and_grad_scaler" {
  let p0 = @spec.Tensor::from_array([2.0, -3.0], shape=[2])
  let opt = @opt.adamw(lr=0.1, weight_decay=0.01)
  let st0 = @opt.GradTransform::init(opt, [p0])
  let (u, _st1) = @opt.update_pytree(
    opt,
    @spec.Tensor::from_array([1.0, -1.0], shape=[2]),
    st0,
    params=p0,
  )
  let p1 = @opt.apply_updates(p0, u)
  assert_true(p1.to_doubles()[0] < 2.0)
  assert_true(p1.to_doubles()[1] > -3.0)

  let scaler = @opt.GradScaler::new(
    config=@opt.ScalerConfig::resolve(init_scale=64.0, growth_interval=2),
  )
  let s0 = scaler.init()
  let bad_g = @spec.Tensor::from_array([1.0 / 0.0, 0.0], shape=[2])
  let (p_skip, s_bad, ok_bad) = scaler.step_updates(s0, p0, bad_g, u)
  assert_false(ok_bad)
  assert_eq(p_skip.to_doubles(), [2.0, -3.0])
  assert_eq(s_bad.scale, 32.0)

  let good_g = @spec.Tensor::from_array([1.0, -1.0], shape=[2])
  let (_, s1, ok1) = scaler.step_updates(s_bad, p0, good_g, u)
  assert_true(ok1)
  let (_, s2, ok2) = scaler.step_updates(s1, p0, good_g, u)
  assert_true(ok2)
  assert_eq(s2.scale, 64.0)
}
