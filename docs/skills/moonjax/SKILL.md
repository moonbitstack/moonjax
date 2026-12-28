---
name: moonjax
description: Pure differentiable programming and composable transforms (grad, jvp, vjp, hessian, hvp, vmap, jet, state trees, jit, pmap) for MoonBit.
---

# moonjax

Use `moonbitstack/moonjax` for automatic differentiation, pytree and state-tree gradients, array/conv/FFT/linalg operations, Jaxpr tracing with egraph stabilization, and `moonggml` JIT lowering. It has no neural-network or optimiser code.

Install with `moon add moonbitstack/moonjax`; import `"moonbitstack/moonjax"` as `@moonjax` (and `"moonbitstack/moonjax/spec"` when naming `@spec.Tensor`).

## Gradient of a scalar function

```mbt
test "skill gradient" {
  let x = @moonjax.Tensor::from_array([1.2, 1.5], shape=[2])
  let (value, grad) = @moonjax.value_and_grad(
    fn(z) { (z * z).sum() },
    x,
  )
  assert_true((value.item() - 3.69).abs() < 1.0e-9)
  assert_true((grad.to_doubles()[0] - 2.4).abs() < 1.0e-9)
}
```

## Higher order and vectorisation

```mbt
test "skill hessian and vmap" {
  let x = @moonjax.Tensor::from_array([2.0, 3.0], shape=[2])
  let h = @moonjax.hessian(fn(z) { (z * z * z).sum() }, x).to_doubles()
  assert_true((h[0] - 12.0).abs() < 1.0e-6)
  assert_true((h[3] - 18.0).abs() < 1.0e-6)

  let batch = @moonjax.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let g = @moonjax.vmap(z => @moonjax.grad(u => (u * u * u).sum(), z), batch)
  assert_eq(g.to_doubles(), [3.0, 12.0, 27.0, 48.0])
}
```

## Trace the IR and JIT lower

```mbt
test "skill jaxpr and jit" {
  let jp = @moonjax.make_jaxpr(
    args => {
      let a = args[0]
      [a * a + a]
    },
    [@moonjax.ShapedArray::new([2])],
  )
  assert_true(jp.pretty().contains("Binary(Mul)"))
  let compiled = @moonjax.jit(
    args => {
      let z = args[0]
      [z * z + @moonjax.Tensor::scalar(2.0) * z]
    },
    donate_argnums=[0],
  )
  let out = compiled.call([
    @moonjax.Tensor::from_array([1.0, 2.0, 3.0], shape=[3]),
  ])
  assert_true(compiled.used_ggml())
  assert_true((out[0].to_doubles()[2] - 15.0).abs() < 1.0e-5)
}
```

## Rules that matter

- Callbacks passed to transforms must be typed `(Tensor) -> Tensor raise @moonjax.Refused`; arrow functions infer the effect in short bodies.
- `grad` requires scalar output. For vector output use `jacfwd`, `jacrev` or `vjp`.
- `Tape::new()` installs a trace handler; `Tape::backward` pops it. Do not reuse a tape after backward.
- `make_jaxpr` accepts scalar literals inside the traced function; non-scalar tensor constants raise `TraceEscape`.
- `@moonjax` re-exports `Tensor`, `grad`, `jvp`, `vjp`, `hessian`, `hvp`, `jet`, `vmap`, `cond`, `scan`, `associative_scan`, `while_loop`, `fixed_point`, `remat_vjp`, `make_jaxpr`, `jit`, `pmap`, `shard_map` and `tree_*` helpers. Package-specific types such as `PrngKey`, `Tape`, `DeviceMesh` and `Sharding` live in `moonjax/trace` and `moonjax/jit`; state-tree types (`GraphDef`, `GraphState`, `VarRef`, `TreeFilter`) live in `moonjax/tree`.
- Use `grad_state` / `value_and_grad_state` with `@tree.VarRef` handles for tied or tagged trainable state; use `@tree.split` and `@tree.merge` to separate structure from leaf values.
- `@spec` exports array, convolution, FFT, linear-algebra and mixed-precision helpers; `@moonjax` re-exports them at the root.
