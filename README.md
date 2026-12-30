<div align="center">

<img src="docs/assets/logo.svg" alt="moonjax" width="72" height="72" />

<h1>moonjax</h1>

<p><b>Pure differentiable programming and composable function transforms for MoonBit.</b><br>
Three-state tensors over ten dtypes, pytree and state-tree APIs, a shared 12-primitive typed SSA IR, and transforms that nest without limit.</p>

<p>
<a href="https://moonbitstack.github.io/moonjax/">Home</a> ·
<a href="https://moonbitstack.github.io/moonjax/guide.html">Guide</a> ·
<a href="https://moonbitstack.github.io/moonjax/api.html">API</a> ·
<a href="https://mooncakes.io/docs/moonbitstack/moonjax">mooncakes</a>
</p>

</div>

```bash
moon add moonbitstack/moonjax
```

## Quick start

```mbt
test "readme quick start" {
  let x = @moonjax.Tensor::from_array([1.2, 1.5], shape=[2])
  let (value, grad) = @moonjax.value_and_grad(
    fn(z) { (z * z).sum() },
    x,
  )
  assert_true((value.item() - 3.69).abs() < 1.0e-9)
  let g = grad.to_doubles()
  assert_true((g[0] - 2.4).abs() < 1.0e-9)
  assert_true((g[1] - 3.0).abs() < 1.0e-9)
}
```

## Transforms

| Group | Entry points |
| :-- | :-- |
| Reverse and forward | `grad`, `value_and_grad`, `value_and_grad_aux`, `jvp`, `vjp`, `linearize`, `hvp`, `jacfwd`, `jacrev`, `hessian`, `jet` |
| Vectorisation | `vmap`, `vmap_axes`, `vmap2`, `vmap_pytree` |
| Structures | `grad_pytree`, `tree_flatten`, `tree_leaves`, `tree_map`, `tree_unflatten`, `grad_state`, `value_and_grad_state` |
| Control flow | `cond`, `switch`, `scan`, `associative_scan`, `scan_ckpt`, `while_loop`, `fori_loop` |
| Checkpointing and solvers | `remat`, `remat_vjp`, `checkpoint`, `checkpoint_vjp`, `fixed_point`, `custom_root` |
| Custom rules and guards | `custom_vjp`, `custom_jvp`, `checkify`, `no_grad`, `with_autocast` |
| Compilation | `jit`, `jit_state`, `pmap`, `shard_map` |
| Tracing | `make_jaxpr`, `eval_shape`, `eval_jaxpr`, `linearize_ir`, `transpose_ir`, `lower_meta_tile` |

## Tensor operations and dtypes

| Area | Highlights |
| :-- | :-- |
| Dtypes | `F64`, `F32`, `F16`, `Bf16`, `F8E4M3`, `F8E5M2`, `I32`, `Bool`, `C64`, `C128` |
| Indexing and shape | slicing `x[i]`, `x[a:b]`, `gather`, `scatter_add`, `at_set`, `take_along`, `pad`, `concat`, `stack`, `split`, `roll`, `tile`, `flip`, `sort_1d`, `topk` |
| Math and activations | `sin`, `cos`, `tanh`, `sigmoid`, `silu`, `gelu`, `softplus`, `erf`, `lgamma`, `digamma`, `clamp`, `nan_to_num` |
| Reductions | `sum`, `mean`, `max_axis`, `min_axis`, `prod_reduce`, `cumsum`, `cumprod`, `logsumexp`, `l2_norm`, `var_axis`, `std_axis` |
| Convolution and windows | `conv1d_general`, `conv2d_general`, `conv_transpose2d`, `reduce_window_1d`, `unfold`, `einsum` |
| Linear algebra and FFT | `matmul`, `solve`, `solve_triangular`, `cholesky`, `qr`, `svd`, `svd_values`, `eigh`, `slogdet`, `rfft`, `irfft`, `rfft2`, `irfft2`, `cabs`, `polar`, `conj`, `real`, `imag` |

## Packages

| Package | Responsibility |
| :-- | :-- |
| `moonjax` | Root package re-exporting the public surface |
| `spec` | 3-state `Tensor`, ten dtypes, array/conv/FFT/linalg operations, custom VJP/JVP entries, `Pytree`, `PrimitiveRule`, `TraceHandler`, `PrimitiveRegistry` |
| `ir` | 12-meta-primitive typed SSA `Jaxpr` with `dce`, `cse`, `optimize_egraph`, `linearize_ir`, `transpose_ir`, `lower_meta_tile`, `pretty`, `to_json` and `eval_jaxpr` |
| `trace` | Trace stack: `grad`, `jvp`, `vjp`, `hvp`, `hessian`, `jet`, `vmap`, `cond`, `scan`, `checkpoint`, `fixed_point`, `Tape`, `PrngKey`, mixed-precision autocast |
| `tree` | `GraphDef` / `GraphState` split and merge, `VarRef` handles, keyed path mapping, `TreeFilter` algebra |
| `ast` | Compile-time generators for `#jax.pytree`, `#jax.fn` and `#jax.grad` |
| `jit` | `Jaxpr` lowering to a `moonggml` graph with caching, `JitConfig`, `InputSpec`, `DeviceMesh`, `pmap` and `shard_map` |
| `laws` | Pure invariants checked with `moon prove` |

## Higher order and vectorisation

```mbt
test "readme nested transforms" {
  let t = @moonjax.Tensor::scalar(2.0)
  let d2 = @moonjax.grad(
    fn(s) { @moonjax.grad(fn(u) { u * u * u * u }, s) },
    t,
  )
  assert_eq(d2.item(), 48.0)

  let batch = @moonjax.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let grads = @moonjax.vmap(
    z => @moonjax.grad(u => (u * u * u).sum(), z),
    batch,
  )
  assert_eq(grads.to_doubles(), [3.0, 12.0, 27.0, 48.0])
}
```

## State trees

```mbt
test "readme state trees" {
  let shared = @tree.VarRef::new(
    @moonjax.Tensor::from_array([2.0, 3.0]),
    tag="param",
  )
  let stat = @tree.VarRef::new(
    @moonjax.Tensor::from_array([0.0]),
    tag="stat",
  )
  let refs : Array[(String, @tree.VarRef[@moonjax.Tensor])] = [
    ("embed", shared),
    ("head", shared.share()),
    ("bn_mean", stat),
  ]
  let (def, state) = @tree.split(refs)
  assert_eq(def.unique_ids.length(), 2)
  assert_eq(state.length(), 2)
  let (loss, grads) = @moonjax.value_and_grad_state(
    rs => {
      rs[2].1.set(@moonjax.Tensor::from_array([42.0]))
      (rs[0].1.get() * rs[1].1.get()).sum()
    },
    refs,
    wrt=@tree.Tag("param"),
  )
  assert_true((loss.item() - 13.0).abs() < 1.0e-9)
  assert_eq(grads.values[0].to_doubles(), [4.0, 6.0])
  assert_eq(stat.get().item(), 42.0)
}
```

## Traced IR and JIT

```mbt
test "readme jaxpr and jit" {
  let jaxpr = @moonjax.make_jaxpr(
    args => {
      let a = args[0]
      [a * a + a]
    },
    [@moonjax.ShapedArray::new([2])],
  )
  assert_true(jaxpr.pretty().contains("Binary(Mul)"))
  let compiled = @moonjax.jit(
    args => {
      let x = args[0]
      [x * x + @moonjax.Tensor::scalar(2.0) * x]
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

## Conformance

CI (`.github/workflows/ci.yml`) runs across `ubuntu-26.04`, `macos-26`, and `windows-2025`:

- `moon check --target all --deny-warn`, `moon build --target all`, and `moon test --target all --deny-warn`
- `moon prove src/laws` with Z3 (Linux) and law tests in the dedicated `conformance` job
- Native execution of `src/examples/*`, `moon fmt --check`, `moon info --target all` interface sync, `agentskills validate docs/skills/moonjax`, `scripts/check_snippets.py`, JS browser demo build, `scripts/gen_api.py`, and `scripts/check_site.py`

## Licence

Apache-2.0. See [LICENSE](LICENSE).
