name = "moonbitstack/moonjax"

version = "0.4.0"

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
  "moonbitstack/moonknob@0.5.0",
  "moonbitstack/moonward@0.5.0",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonast@0.6.0",
  "moonbitstack/moonggml@0.2.0",
  "moonbitstack/moontile@0.2.0",
  "moonbitstack/moondask@0.2.0",
  "moonbitstack/moonjson@0.8.0",
  "moonbitstack/moonnum@0.7.0",
  "moonbitstack/moonrand@0.5.0",
  "moonbitstack/moonstl@0.8.0",
  "moonbitstack/moonvec@0.3.0",
}

source = "src"
