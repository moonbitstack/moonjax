// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() <= tol
}

///|
test "Wave5 spec: math, reductions, index, linalg, reindex, complex" {
  // Special math & finite-diff VJP verification
  let x = @spec.Tensor::from_array([0.4])
  let g_erf = @trace.grad(v => @spec.erf(v).sum(), x).to_doubles()[0]
  let h = 1.0e-5
  let fd_erf = (
      @spec.erf(@spec.Tensor::from_array([0.4 + h])).item() -
      @spec.erf(@spec.Tensor::from_array([0.4 - h])).item()
    ) /
    (2.0 * h)
  assert_true(approx(g_erf, fd_erf, tol=1.0e-5))
  assert_true(
    approx(@spec.erfc(x).item() + @spec.erf(x).item(), 1.0, tol=1.0e-9),
  )

  let g_lgamma = @trace.grad(
      v => @spec.lgamma(v).sum(),
      @spec.Tensor::from_array([2.5]),
    ).to_doubles()[0]
  let fd_lg = (
      @spec.lgamma(@spec.Tensor::from_array([2.5 + h])).item() -
      @spec.lgamma(@spec.Tensor::from_array([2.5 - h])).item()
    ) /
    (2.0 * h)
  assert_true(approx(g_lgamma, fd_lg, tol=1.0e-4))
  assert_true(
    approx(
      @spec.gelu(x).item(),
      0.5 *
      0.4 *
      (1.0 + @spec.erf(@spec.Tensor::from_array([0.4 / 2.0.sqrt()])).item()),
      tol=1.0e-9,
    ),
  )
  assert_true(
    approx(@spec.silu(x).item(), 0.4 / (1.0 + @math.exp(-0.4)), tol=1.0e-9),
  )
  assert_true(
    approx(
      @spec.atan2(
        @spec.Tensor::from_array([1.0]),
        @spec.Tensor::from_array([1.0]),
      ).item(),
      @math.PI / 4.0,
      tol=1.0e-9,
    ),
  )

  // clamp & nan_to_num
  let clamped = @spec.clamp(
    @spec.Tensor::from_array([-2.0, 0.5, 5.0]),
    lo=0.0,
    hi=1.0,
  ).to_doubles()
  assert_true(
    approx(clamped[0], 0.0) &&
    approx(clamped[1], 0.5) &&
    approx(clamped[2], 1.0),
  )
  let cleaned = @spec.nan_to_num(
    @spec.Tensor::from_array([0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, 2.0]),
    nan=0.0,
    posinf=9.0,
    neginf=-9.0,
  ).to_doubles()
  assert_true(
    approx(cleaned[0], 0.0) &&
    approx(cleaned[1], 9.0) &&
    approx(cleaned[2], -9.0) &&
    approx(cleaned[3], 2.0),
  )

  // Reductions: var_axis, std_axis, prod_reduce, cumsum, topk
  let v = @spec.Tensor::from_array([3.0, 1.0, 4.0, 2.0])
  assert_true(approx(@spec.prod_reduce(v).item(), 24.0))
  assert_true(approx(@spec.var_axis(v).item(), 1.25))
  assert_true(approx(@spec.cumsum(v).to_doubles()[3], 10.0))
  let (tk_v, tk_i) = @spec.topk(v, k=2)
  assert_eq(tk_i, [2, 0])
  assert_true(
    approx(tk_v.to_doubles()[0], 4.0) && approx(tk_v.to_doubles()[1], 3.0),
  )
  let g_tk = @trace.grad(t => @spec.topk(t, k=2).0.sum(), v).to_doubles()
  assert_true(
    approx(g_tk[0], 1.0) &&
    approx(g_tk[1], 0.0) &&
    approx(g_tk[2], 1.0) &&
    approx(g_tk[3], 0.0),
  )

  // Immutable at_set / at_add / scatter_reduce duplicate index accumulation
  let base = @spec.Tensor::from_array([0.0, 0.0, 0.0])
  let upd = @spec.Tensor::from_array([1.0, 2.0, 5.0])
  let acc = @spec.at_add(base, [1, 1, 2], upd)
  assert_true(
    approx(acc.to_doubles()[1], 3.0) && approx(acc.to_doubles()[2], 5.0),
  )
  let (_, g_upd) = @trace.value_and_grad(
    u => @spec.at_add(base, [1, 1, 2], u).sum(),
    upd,
  )
  assert_true(
    approx(g_upd.to_doubles()[0], 1.0) &&
    approx(g_upd.to_doubles()[1], 1.0) &&
    approx(g_upd.to_doubles()[2], 1.0),
  )

  let s_max = @spec.scatter_reduce(
    @spec.Tensor::from_array([1.0, 0.0, 2.0]),
    @spec.Tensor::from_array([4.0, 3.0]),
    [1, 1],
    mode=@spec.Max,
  )
  assert_true(approx(s_max.to_doubles()[1], 4.0))
  let s_set = @spec.at_set(
    @spec.Tensor::from_array([10.0, 20.0, 30.0]),
    [0, 2],
    @spec.Tensor::from_array([7.0, 9.0]),
  )
  assert_true(
    approx(s_set.to_doubles()[0], 7.0) &&
    approx(s_set.to_doubles()[1], 20.0) &&
    approx(s_set.to_doubles()[2], 9.0),
  )

  // Shape/distance ops
  let pts = @spec.Tensor::from_array([0.0, 0.0, 3.0, 4.0], shape=[2, 2])
  let dm = @spec.cdist(pts, pts).to_doubles()
  assert_true(approx(dm[1], 5.0, tol=1.0e-5))
  assert_eq(@spec.squeeze(@spec.unsqueeze(v, axis=0), axis=0).shape(), [4])
  assert_eq(@spec.flip(v).to_doubles()[0], 2.0)
  assert_eq(@spec.roll(v, shift=1).to_doubles()[0], 2.0)
  assert_eq(
    @spec.diag(@spec.Tensor::from_array([2.0, 5.0])).to_doubles()[3],
    5.0,
  )

  // Linalg: solve (implicit adjoint), qr, svd, eigh, slogdet, rfft2/irfft2, complex Wirtinger
  let a = @spec.Tensor::from_array([3.0, 1.0, 1.0, 2.0], shape=[2, 2])
  let b = @spec.Tensor::from_array([9.0, 8.0], shape=[2])
  let sol = @spec.solve(a, b).to_doubles()
  assert_true(
    approx(sol[0], 2.0, tol=1.0e-6) && approx(sol[1], 3.0, tol=1.0e-6),
  )
  let gb = @trace.grad(bb => @spec.solve(a, bb).sum(), b).to_doubles()
  let fd_b0 = (
      @spec.solve(a, @spec.Tensor::from_array([9.0 + h, 8.0], shape=[2]))
      .sum()
      .item() -
      @spec.solve(a, @spec.Tensor::from_array([9.0 - h, 8.0], shape=[2]))
      .sum()
      .item()
    ) /
    (2.0 * h)
  assert_true(approx(gb[0], fd_b0, tol=1.0e-5))

  let (sgn, ld) = @spec.slogdet(a)
  assert_true(sgn > 0.0 && approx(ld.item(), @math.ln(5.0), tol=1.0e-6))
  let (q, r) = @spec.qr(a)
  assert_eq(q.shape(), [2, 2])
  assert_eq(r.shape(), [2, 2])
  let (u, s, vt) = @spec.svd(a)
  assert_eq(u.shape(), [2, 2])
  assert_eq(s.shape(), [2])
  assert_eq(vt.shape(), [2, 2])
  let (evals, evecs) = @spec.eigh(a)
  assert_eq(evals.shape(), [2])
  assert_eq(evecs.shape(), [2, 2])

  let img = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let rec = @spec.irfft2(@spec.rfft2(img), cols=2).to_doubles()
  assert_true(approx(rec[0], 1.0) && approx(rec[3], 4.0))

  let z = @spec.Tensor::from_array([3.0, 4.0], shape=[2])
  assert_true(approx(@spec.cabs(z).item(), 5.0, tol=1.0e-5))
  assert_true(approx(@spec.conj(z).to_doubles()[1], -4.0))

  // Jittor reindex / reindex_reduce / grid_sample / conv_transpose2d
  let rx = @spec.reindex(v, [4], oc => Some([3 - oc[0]]))
  assert_true(approx(rx.to_doubles()[0], 2.0))
  let rr = @spec.reindex_reduce(v, [2], ic => Some([ic[0] % 2]))
  assert_true(
    approx(rr.to_doubles()[0], 7.0) && approx(rr.to_doubles()[1], 3.0),
  )

  let gi = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[1, 1, 2, 2])
  let gg = @spec.Tensor::from_array([0.0, 0.0], shape=[1, 1, 1, 2])
  let gs = @spec.grid_sample(gi, gg)
  assert_true(approx(gs.item(), 2.5, tol=1.0e-6))
  let g_grid = @trace.grad(gr => @spec.grid_sample(gi, gr).sum(), gg).to_doubles()
  assert_true(
    approx(g_grid[0], 0.5, tol=1.0e-5) && approx(g_grid[1], 1.0, tol=1.0e-5),
  )

  let ct = @spec.conv_transpose2d(
    @spec.Tensor::from_array([1.0], shape=[1, 1, 1, 1]),
    @spec.Tensor::from_array([2.0, 3.0, 4.0, 5.0], shape=[1, 1, 2, 2]),
  )
  assert_eq(ct.shape(), [1, 1, 2, 2])
  assert_true(approx(ct.to_doubles()[3], 5.0))
}

///|
test "Wave5 tree: NNX tied VarRef split/merge/grad_state and TreeFilter" {
  // Tied embedding & head sharing the exact same VarRef id
  let shared = @tree.VarRef::new(
    @spec.Tensor::from_array([2.0, 3.0]),
    tag="param",
  )
  let stat = @tree.VarRef::new(@spec.Tensor::from_array([0.0]), tag="stat")
  let refs : Array[(String, @tree.VarRef[@spec.Tensor])] = [
    ("embed", shared),
    ("head", shared.share()),
    ("bn_mean", stat),
  ]
  let (def, state) = @tree.split(refs)
  assert_eq(state.length(), 2) // shared deduplicated to 1 leaf!
  let merged = @tree.merge(def, state)
  assert_eq(merged[0].1.id, merged[1].1.id)

  // grad_state accumulates gradient from both tied uses (2x) and updates non-diff stat in place
  let (loss, grads) = @trace.value_and_grad_state(
    rs => {
      rs[2].1.set(@spec.Tensor::from_array([42.0]))
      (rs[0].1.get() * rs[1].1.get()).sum()
    },
    refs,
    wrt=@tree.Tag("param"),
  )
  assert_true(approx(loss.item(), 13.0))
  assert_eq(grads.length(), 1)
  // d/dw (w * w) = 2w = [4.0, 6.0]
  assert_true(approx(grads.values[0].to_doubles()[0], 4.0))
  assert_true(approx(grads.values[0].to_doubles()[1], 6.0))
  assert_true(approx(refs[2].1.get().item(), 42.0))

  // TreeFilter boolean algebra partition/combine
  let f_param = @tree.Tag("param")
  let f_stat = @tree.Tag("stat")
  let kp0 : @tree.KeyPath = { entries: [@tree.Attr("embed")], }
  let kp1 : @tree.KeyPath = { entries: [@tree.Attr("bn_mean")], }
  assert_true((f_param | f_stat).matches(kp1, "stat"))
  assert_true((f_param & f_stat.negate()).matches(kp0, "param"))
  let entries = [(kp0, "param", shared.get()), (kp1, "stat", stat.get())]
  let (m, r) = @tree.partition(entries, f_param)
  assert_eq(m.length(), 1)
  assert_eq(r.length(), 1)
  assert_eq(@tree.combine(m, r).length(), 2)
}

///|
test "Wave5 ir & trace: linearize_ir, jet, autocast, eval_shape, switch, scan_ckpt, tape, checkify" {
  // IR linearize_ir + transpose_ir + tile plan + JSON export
  let jaxpr = @trace.make_jaxpr(ins => [ins[0] * ins[1] + ins[0]], [
    @spec.ShapedArray::new([2]),
    @spec.ShapedArray::new([2]),
  ])
  let lin = @ir.linearize_ir(jaxpr)
  let rev = @ir.transpose_ir(lin)
  assert_true(rev.eqns.length() > 0)
  assert_true(@ir.lower_meta_tile(jaxpr).length() > 0)
  assert_true(jaxpr.to_json().contains("\"eqns\""))

  // E-graph numerical stabilization rewrites naive log(sum(exp(x))) -> logsumexp(x) (no Inf/NaN at 1000.0)
  let lse_j = @trace.make_jaxpr(ins => [ins[0].exp().sum().log()], [
    @spec.ShapedArray::new([2]),
  ])
  let opt_j = lse_j.optimize_egraph()
  let lse_out = @ir.eval_jaxpr(opt_j, [
    @spec.Tensor::from_array([1000.0, 1001.0]),
  ])[0].item()
  assert_true(!lse_out.is_nan() && !lse_out.is_inf())
  assert_true(
    approx(lse_out, 1001.0 + @math.ln(1.0 + @math.exp(-1.0)), tol=1.0e-6),
  )

  // value_and_grad_aux (single forward pass)
  let (y, aux, g) = @trace.value_and_grad_aux(
    x => {
      let s = (x * x).sum()
      (s, "aux_ok")
    },
    @spec.Tensor::from_array([3.0, 4.0]),
  )
  assert_eq(aux, "aux_ok")
  assert_true(approx(y.item(), 25.0))
  assert_true(approx(g.to_doubles()[0], 6.0) && approx(g.to_doubles()[1], 8.0))

  // Zero-alloc eval_shape on 10^9-element symbolic shapes
  let big_shapes = @trace.eval_shape(ins => [ins[0].matmul(ins[1])], [
    @spec.ShapedArray::new([100000, 10000]),
    @spec.ShapedArray::new([10000, 64]),
  ])
  assert_eq(big_shapes[0].shape, [100000, 64])

  // Taylor jet 4th derivative of sin(x) at x = 0.7 equals sin(0.7)
  let x0 = @spec.Tensor::from_array([0.7])
  let one = @spec.Tensor::from_array([1.0])
  let zero = @spec.Tensor::from_array([0.0])
  let (p, ds) = @trace.jet(t => t.sin(), x0, [one, zero, zero, zero])
  assert_true(approx(p.item(), @math.sin(0.7), tol=1.0e-9))
  assert_true(approx(ds[0].item(), @math.cos(0.7), tol=1.0e-9))
  assert_true(approx(ds[1].item(), -@math.sin(0.7), tol=1.0e-9))
  assert_true(approx(ds[2].item(), -@math.cos(0.7), tol=1.0e-9))
  assert_true(approx(ds[3].item(), @math.sin(0.7), tol=1.0e-9))

  // Lexical with_autocast
  let (dt_mm, dt_red) = @trace.with_autocast(
    compute_dtype=@spec.Bf16,
    accum_dtype=@spec.F32,
    () => {
      (
        @trace.autocast_dtype(is_reduction=false),
        @trace.autocast_dtype(is_reduction=true),
      )
    },
  )
  assert_eq(dt_mm, @spec.Bf16)
  assert_eq(dt_red, @spec.F32)
  assert_eq(@trace.current_autocast(), None)

  // switch & fori_loop & scan_ckpt
  let sw = @trace.switch(
    1,
    [a => a + @spec.Tensor::scalar(1.0), a => a * @spec.Tensor::scalar(3.0)],
    @spec.Tensor::scalar(4.0),
  )
  assert_true(approx(sw.item(), 12.0))
  let fl = @trace.fori_loop(
    0,
    4,
    (_i, c) => c + @spec.Tensor::scalar(2.0),
    @spec.Tensor::scalar(1.0),
  )
  assert_true(approx(fl.item(), 9.0))
  let xs = Array::make(16, @spec.Tensor::scalar(1.0))
  let (sc_out, saved_ckpts) = @trace.scan_ckpt(
    (c, inp) => c + inp,
    @spec.Tensor::scalar(0.0),
    xs,
    chunk=4,
  )
  assert_true(approx(sc_out.item(), 16.0))
  assert_true(saved_ckpts <= 4)

  // Lexical with_tape + no_grad + jacobian
  let jac = @trace.with_tape(tape => {
    let tx = tape.watch(@spec.Tensor::from_array([2.0, 3.0]))
    let ty = tx * tx
    tape.jacobian(ty, tx)
  }).to_doubles()
  assert_true(approx(jac[0], 4.0) && approx(jac[3], 6.0))
  let ng = @trace.no_grad(() => @trace.is_no_grad())
  assert_true(ng && !@trace.is_no_grad())

  // checkify detects NaN from 0.0 / 0.0
  let (_, err_nan) = @trace.checkify(() => {
    @spec.Tensor::from_array([0.0]) / @spec.Tensor::from_array([0.0])
  })
  assert_true(err_nan is Some(_))
  let (ok_val, err_ok) = @trace.checkify(() => {
    @spec.Tensor::from_array([2.0]) * @spec.Tensor::from_array([3.0])
  })
  assert_true(ok_val is Some(_) && err_ok is None)
}

///|
test "Wave5 jit: InputSpec OnRetrace::Refuse, jit_state, 4-device shard_map" {
  // InputSpec + OnRetrace::Refuse
  let spec = @jit.InputSpec::from_static([[2]])
  let cf = @jit.jit(
    ins => [ins[0] + ins[0]],
    input_spec=spec,
    on_retrace=@jit.Refuse,
  )
  let r1 = cf.call([@spec.Tensor::from_array([1.0, 2.0])])
  assert_true(approx(r1[0].to_doubles()[1], 4.0))
  let mut refused = false
  let _ = cf.call([@spec.Tensor::from_array([1.0, 2.0, 3.0])]) catch {
    _ => {
      refused = true
      []
    }
  }
  assert_true(refused)
  assert_eq(cf.stats().compile_count, 1)
  assert_true(cf.to_ir_json().contains("\"invars\""))

  // jit_state inplace update without recompilation
  let w = @tree.VarRef::new(@spec.Tensor::from_array([1.0, 2.0]))
  let refs = [("w", w)]
  let sf = @jit.jit_state(refs, ls => [ls[0] + ls[0]])
  sf.call(refs)
  sf.call(refs)
  assert_eq(sf.compile_count(), 1)
  assert_true(approx(w.get().to_doubles()[0], 4.0))

  // 4-device simulated shard_map tensor-parallel matmul matches single-device (< 1e-10)
  let mesh = @jit.DeviceMesh::new(
    devices=[@cpu.Cpu::new(), @cpu.Cpu::new(), @cpu.Cpu::new(), @cpu.Cpu::new()],
    axis_names=["tp"],
  )
  let lhs = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], shape=[
    4, 2,
  ])
  let rhs = @spec.Tensor::from_array([1.0, 0.0, 0.0, 2.0], shape=[2, 2])
  let ref_out = lhs.matmul(rhs).to_doubles()
  let sharded_out = @jit.shard_map(
    local_ins => local_ins[0].matmul(local_ins[1]),
    [lhs, rhs],
    mesh~,
    in_specs=[
      @jit.PartSpec::new([Some("tp"), None]),
      @jit.PartSpec::replicated(),
    ],
    out_spec=@jit.PartSpec::new([Some("tp"), None]),
  ).to_doubles()
  for i = 0; i < ref_out.length(); i = i + 1 {
    assert_true(approx(sharded_out[i], ref_out[i], tol=1.0e-10))
  }
  // Collective adjoint duality check
  let s_in = [
    @spec.Tensor::from_array([1.0, 2.0]),
    @spec.Tensor::from_array([3.0, 4.0]),
  ]
  let gathered = @jit.all_gather(s_in, axis=0)
  assert_eq(gathered.shape(), [4])
  let scattered = @jit.psum_scatter(s_in, axis=0)
  assert_eq(scattered.length(), 2)
  assert_true(
    approx(scattered[0].item(), 4.0) && approx(scattered[1].item(), 6.0),
  )
}
