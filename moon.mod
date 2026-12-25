name = "moonbitstack/moonjax"

version = "0.3.1"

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
  "moonbitstack/moonknob@0.4.0",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonast@0.4.0",
  "moonbitstack/moonggml@0.1.6",
  "moonbitstack/moonnum@0.5.0",
  "moonbitstack/moonrand@0.3.1",
  "moonbitstack/moonstl@0.7.1",
  "moonbitstack/moonvec@0.2.6",
}

source = "src"
