///|
fn composition_close(got : Double, want : Double, tol : Double) -> Unit {
  let diff = (got - want).abs()
  if diff > tol {
    abort("expected \{want}, got \{got} (diff=\{diff} > \{tol})")
  }
}

///|
fn quartic(s : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  s.pow_scalar(4.0)
}

///|
fn quad_map(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  z.pow_scalar(2.0) + z
}

///|
fn cube_sum(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  z.pow_scalar(3.0).sum()
}

///|
fn quartic_d1(s : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  @trace.grad(quartic, s)
}

///|
fn quartic_d2(s : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  @trace.grad(quartic_d1, s)
}

///|
test "jvp agrees with jacfwd on a vector map" {
  let x = @spec.Tensor::from_array([1.0, 2.0], shape=[2])
  let v = @spec.Tensor::from_array([0.5, -1.0], shape=[2])
  let (y, dy) = @trace.jvp(quad_map, x, v)
  let yd = y.to_doubles()
  let dyd = dy.to_doubles()
  composition_close(yd[0], 2.0, 1.0e-12)
  composition_close(yd[1], 6.0, 1.0e-12)
  composition_close(dyd[0], 1.5, 1.0e-12)
  composition_close(dyd[1], -5.0, 1.0e-12)
  let jf = @trace.jacfwd(quad_map, x).to_doubles()
  let jr = @trace.jacrev(quad_map, x).to_doubles()
  let expected = [3.0, 0.0, 0.0, 5.0]
  for i = 0; i < 4; i = i + 1 {
    composition_close(jf[i], expected[i], 1.0e-12)
    composition_close(jr[i], expected[i], 1.0e-12)
  }
}

///|
test "vjp pullback scales with cotangent" {
  let x = @spec.Tensor::from_array([1.2, -0.7], shape=[2])
  let (y, pullback) = @trace.vjp(cube_sum, x)
  composition_close(y.item(), 1.385, 1.0e-12)
  let g1 = pullback(@spec.Tensor::scalar(1.0)).to_doubles()
  let g2 = pullback(@spec.Tensor::scalar(2.0)).to_doubles()
  composition_close(g1[0], 3.0 * 1.44, 1.0e-10)
  composition_close(g1[1], 3.0 * 0.49, 1.0e-10)
  composition_close(g2[0], 2.0 * g1[0], 1.0e-10)
  composition_close(g2[1], 2.0 * g1[1], 1.0e-10)
}

///|
test "nested grad reaches third order" {
  let t = @spec.Tensor::scalar(2.0)
  let d1 = @trace.grad(quartic, t)
  let d2 = @trace.grad(quartic_d1, t)
  let d3 = @trace.grad(quartic_d2, t)
  composition_close(d1.item(), 32.0, 1.0e-12)
  composition_close(d2.item(), 48.0, 1.0e-12)
  composition_close(d3.item(), 48.0, 1.0e-12)
}

///|
test "vmap lifts grad over a batch" {
  let batch = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let grads = @trace.vmap(z => @trace.grad(u => (u * u * u).sum(), z), batch)
  let values = grads.to_doubles()
  let expected = [3.0, 12.0, 27.0, 48.0]
  for i = 0; i < 4; i = i + 1 {
    composition_close(values[i], expected[i], 1.0e-12)
  }
}

///|
test "cond, scan and remat_vjp produce the documented values" {
  let on = @trace.cond(true, z => z * z, z => -z, @spec.Tensor::scalar(3.0))
  let off = @trace.cond(false, z => z * z, z => -z, @spec.Tensor::scalar(3.0))
  composition_close(on.item(), 9.0, 1.0e-12)
  composition_close(off.item(), -3.0, 1.0e-12)
  let (carry, ys) = @trace.scan(
    (c, inp) => (c + inp, (c + inp) * @spec.Tensor::scalar(2.0)),
    @spec.Tensor::scalar(0.0),
    [
      @spec.Tensor::scalar(1.0),
      @spec.Tensor::scalar(2.0),
      @spec.Tensor::scalar(3.0),
    ],
  )
  composition_close(carry.item(), 6.0, 1.0e-12)
  assert_eq(ys.length(), 3)
  composition_close(ys[0].item(), 2.0, 1.0e-12)
  composition_close(ys[1].item(), 6.0, 1.0e-12)
  composition_close(ys[2].item(), 12.0, 1.0e-12)
  let calls : Ref[Int32] = { val: 0, }
  let (y, pullback) = @trace.remat_vjp(
    z => {
      calls.val = calls.val + 1
      z * z * z
    },
    @spec.Tensor::scalar(3.0),
  )
  composition_close(y.item(), 27.0, 1.0e-12)
  assert_eq(calls.val, 1)
  composition_close(pullback(@spec.Tensor::scalar(1.0)).item(), 27.0, 1.0e-12)
  assert_eq(calls.val, 2)
}

///|
test "grad_pytree and tree_map walk nested tuples" {
  let pair = (@spec.Tensor::scalar(3.0), @spec.Tensor::scalar(2.0))
  let grads = @trace.grad_pytree(
    (p : (@spec.Tensor, @spec.Tensor)) => {
      let (a, b) = p
      a * a + b * b * b
    },
    pair,
  )
  composition_close(grads.0.item(), 6.0, 1.0e-12)
  composition_close(grads.1.item(), 12.0, 1.0e-12)
  let leaves = @spec.tree_leaves(pair)
  assert_eq(leaves.length(), 2)
  let bumped = @spec.tree_map(v => v + @spec.Tensor::scalar(1.0), pair)
  composition_close(bumped.0.item(), 4.0, 1.0e-12)
  composition_close(bumped.1.item(), 3.0, 1.0e-12)
}

///|
test "prng keys are deterministic and split cleanly" {
  let key = @trace.PrngKey::new(42UL)
  let a = key.uniform([4], minval=-1.0, maxval=1.0).to_doubles()
  let b = @trace.PrngKey::new(42UL)
    .uniform([4], minval=-1.0, maxval=1.0)
    .to_doubles()
  assert_eq(a, b)
  let keys = key.split(count=3)
  assert_eq(keys.length(), 3)
  let folded = key.fold_in(7UL)
  let c = folded.normal([2], mean=0.0, std=1.0).to_doubles()
  assert_eq(c.length(), 2)
}
