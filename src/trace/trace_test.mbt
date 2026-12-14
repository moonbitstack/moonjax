///|
fn assert_close(got : Double, want : Double, tol : Double) -> Unit {
  let diff = (got - want).abs()
  if diff > tol {
    abort("expected \{want}, got \{got} (diff=\{diff} > \{tol})")
  }
}

///|
fn rosenbrock(x : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  let one = @spec.Tensor::scalar(1.0)
  let hundred = @spec.Tensor::scalar(100.0)
  let e0 = @spec.Tensor::from_array([1.0, 0.0], shape=[1, 2])
  let e1 = @spec.Tensor::from_array([0.0, 1.0], shape=[1, 2])
  let xv = x.reshape([2, 1])
  let x0 = e0.matmul(xv).reshape([])
  let x1 = e1.matmul(xv).reshape([])
  let t1 = one - x0
  let t2 = x1 - x0 * x0
  t1 * t1 + hundred * t2 * t2
}

///|
test "differential parity vs pytorch: rosenbrock grad, hessian, mlp and vmap" {
  let x = @spec.Tensor::from_array([1.2, 1.5], shape=[2])
  let (v, g) = @trace.value_and_grad(rosenbrock, x)
  assert_close(v.item(), 0.4, 1.0e-10)
  let gs = g.to_doubles()
  assert_close(gs[0], -28.4, 1.0e-9)
  assert_close(gs[1], 12.0, 1.0e-9)

  let h = @trace.hessian(rosenbrock, x).to_doubles()
  assert_close(h[0], 1130.0, 1.0e-6)
  assert_close(h[1], -480.0, 1.0e-6)
  assert_close(h[2], -480.0, 1.0e-6)
  assert_close(h[3], 200.0, 1.0e-6)

  // 2-layer MLP (2 -> 4 -> 1, tanh, MSE)
  let xm = @spec.Tensor::from_array([0.5, -0.3], shape=[1, 2])
  let w1 = @spec.Tensor::from_array(
    [0.1, -0.2, 0.3, -0.4, 0.5, 0.1, -0.3, 0.2],
    shape=[2, 4],
  )
  let w2 = @spec.Tensor::from_array([0.4, -0.5, 0.2, 0.3], shape=[4, 1])
  let (mloss, mgw1) = @trace.value_and_grad(
    w => {
      let h1 = xm.matmul(w).tanh()
      let y = h1.matmul(w2)
      (y * y).sum()
    },
    w1,
  )
  assert_close(mloss.item(), 1.9540076969186225e-05, 1.0e-10)
  let want_gw1 = [
    -0.0017506019204068185, 0.0021732722922950805, -0.0008350534808389204, -0.0012403693042665317,
    0.0010503611522440911, -0.0013039633753770482, 0.0005010320885033522, 0.000744221582559919,
  ]
  let got_gw1 = mgw1.to_doubles()
  for i = 0; i < want_gw1.length(); i = i + 1 {
    assert_close(got_gw1[i], want_gw1[i], 1.0e-9)
  }

  // vmap(grad(sum(z^3)))
  let zb = @spec.Tensor::from_array([1.0, 2.0, 3.0, -1.0], shape=[2, 2])
  let vg = @trace.vmap(z => @trace.grad(u => u.pow_scalar(3.0).sum(), z), zb).to_doubles()
  let want_vg = [3.0, 12.0, 27.0, 3.0]
  for i = 0; i < 4; i = i + 1 {
    assert_close(vg[i], want_vg[i], 1.0e-9)
  }
}

///|
test "tape dynamic while loop, remat, scan, pytree and jaxpr" {
  // Tape with dynamic while loop: x^4 via repeated squaring
  let tape = @trace.Tape::new()
  let x = tape.watch(@spec.Tensor::scalar(2.0))
  let mut y = x
  let mut step = 0
  while step < 2 {
    y = y * y
    step = step + 1
  }
  let g = tape.backward(y, [x])[0]
  assert_close(g.item(), 32.0, 1.0e-9)

  // Remat recomputation verification
  let calls : Ref[Int32] = { val: 0, }
  let (ry, rpb) = @trace.remat_vjp(
    z => {
      calls.val = calls.val + 1
      z * z * z
    },
    @spec.Tensor::scalar(3.0),
  )
  assert_close(ry.item(), 27.0, 1.0e-9)
  assert_eq(calls.val, 1)
  let rg = rpb(@spec.Tensor::scalar(1.0))
  assert_close(rg.item(), 27.0, 1.0e-9)
  assert_eq(calls.val, 2)

  // Pytree grad over tuple (a, b)
  let pg = @trace.grad_pytree(
    (pair : (@spec.Tensor, @spec.Tensor)) => {
      let (a, b) = pair
      (a * a + b * b * b).sum()
    },
    (@spec.Tensor::scalar(3.0), @spec.Tensor::scalar(2.0)),
  )
  assert_close(pg.0.item(), 6.0, 1.0e-9)
  assert_close(pg.1.item(), 12.0, 1.0e-9)

  // Scan + make_jaxpr + DCE/CSE
  let (carry, ys) = @trace.scan(
    (c, inp) => (c + inp, (c + inp) * @spec.Tensor::scalar(2.0)),
    @spec.Tensor::scalar(0.0),
    [@spec.Tensor::scalar(1.0), @spec.Tensor::scalar(2.0)],
  )
  assert_close(carry.item(), 3.0, 1.0e-9)
  assert_eq(ys.length(), 2)

  let jaxpr = @trace.make_jaxpr(
      args => {
        let a = args[0]
        let _dead = a + a
        let b = a * a
        let c = a * a
        [b + c]
      },
      [@spec.ShapedArray::new([2])],
    )
    .dce()
    .cse()
  assert_true(jaxpr.eqns.length() <= 2)
}
