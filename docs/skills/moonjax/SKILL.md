---
name: moonjax
description: Pure differentiable programming and composable transforms (grad, jvp, vjp, hessian, vmap, jit) for MoonBit.
---

# moonjax

Use `moonbitstack/moonjax` for composable automatic differentiation, vectorisation and `moonggml` JIT lowering.

## Transforms

```mbt
test "skill hessian" {
  let x = @moonjax.Tensor::from_array([2.0, 3.0], shape=[2])
  let h = @moonjax.hessian(fn(z) { (z * z * z).sum() }, x).to_doubles()
  assert_true((h[0] - 12.0).abs() < 1.0e-6)
  assert_true((h[3] - 18.0).abs() < 1.0e-6)
}
```
