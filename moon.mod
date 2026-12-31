name = "moonbitstack/moonjax"

version = "0.5.0"

readme = "README.md"

repository = "https://github.com/moonbitstack/moonjax"

license = "Apache-2.0"

keywords = [
  "autodiff",
  "differentiable-programming",
  "jax",
  "flax",
  "nnx",
  "grad",
  "jvp",
  "vjp",
  "hessian",
  "vmap",
  "jit",
  "pytree",
  "taylor-jet",
  "mixed-precision",
  "shard-map",
  "scientific-computing",
  "machine-learning",
  "deep-learning",
]

description = "Pure differentiable programming and composable function transforms: 3-state Tensor, NNX GraphDef split/merge, Jaxpr IR, #jax macros, Taylor jet, and moonggml JIT."

import {
  "moonbitstack/moonknob@0.5.1",
  "moonbitstack/moonward@0.5.1",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonast@0.6.1",
  "moonbitstack/moonggml@0.3.0",
  "moonbitstack/moontile@0.3.0",
  "moonbitstack/moondask@0.4.0",
  "moonbitstack/moonjson@0.8.1",
  "moonbitstack/moonnum@0.7.1",
  "moonbitstack/moonrand@0.5.0",
  "moonbitstack/moonstl@0.8.1",
  "moonbitstack/moonvec@0.4.0",
}

source = "src"
