# moonjax

Pure differentiable programming and composable higher-order function transforms for MoonBit. Neural network layers and deep-learning optimisers live in `moondl`, keeping `moonjax` free of deep-learning dependencies for scientific, control, physics and probabilistic callers.

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `spec` | 3-state `Tensor` (`Eager`/`Symbolic`/`Traced`), full `DType` (`F64`/`F32`/`F16`/`Bf16`/`F8E4M3`/`F8E5M2`/`I32`/`Bool`/`C64`/`C128`), slicing `#alias("_[_]")`/`#alias("_[_:_]")`, `gather`/`scatter_add`/`conv1d_general`/`conv2d_general`/`reduce_window_1d`/`einsum`, `cholesky`/`solve_triangular`/`svd_values`/`rfft`/`irfft`, `logsumexp`/`softplus`/`log1p`/`expm1`, closure `custom_vjp`/`custom_jvp`, `Pytree`, `PrimitiveRule`, `TraceHandler` |
| `ir` | 12-meta-primitive typed SSA `Jaxpr` with DCE, CSE, `moonstl/egraph` equality saturation & numerical stabilization (`optimize_egraph`), and evaluator |
| `trace` | Composable trace stack (`grad`, `value_and_grad`, `jvp`, `vjp`, `hvp`, `jacfwd`, `jacrev`, `hessian`, `vmap`, `vmap_axes`, `vmap2`, `cond`, `scan`, `associative_scan`, `while_loop`, `checkpoint`/`checkpoint_vjp`, `fixed_point`, `custom_root`, `Tape`, `PrngKey`) |
| `ast` | Compile-time `@moonast/gen.Generator` implementations for `#jax.pytree`, `#jax.fn` and `#jax.grad` |
| `jit` | `Jaxpr` optimization + lowering to `moonggml.Graph` with `donate_argnums`, `DeviceMesh` and `pmap` |
| `laws` | Formally proved invariants checked with `moon prove` |

## Quick Start

```mbt
test "readme quick start" {
  let x = @moonjax.Tensor::from_array([1.2, 1.5], shape=[2])
  let g = @moonjax.grad(fn(z) { (z * z).sum() }, x).to_doubles()
  assert_true((g[0] - 2.4).abs() < 1.0e-9)
  assert_true((g[1] - 3.0).abs() < 1.0e-9)
}
```

## Consistency

| Benchmark | Reference | Max Error |
| :---: | :---: | :---: |
| Rosenbrock `grad` & `hessian` | PyTorch 2.11.0 `torch.func` & FD `1e-6` | `< 1e-6` |
| 2-Layer MLP (`tanh` + MSE) | PyTorch 2.11.0 `torch.func.grad` | `< 1e-9` |
| `vmap(grad(z^3))` | PyTorch 2.11.0 `vmap(grad)` | `< 1e-9` |

## Conformance

- Formal laws in `src/laws` verified with `moon prove src/laws`.
- Differential numerical gradient and higher-order transform checks against finite differences and PyTorch (`scripts/verify_jax_ref.py`).
- All 4 targets (`wasm`, `wasm-gc`, `js`, `native`) tested on CI.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
