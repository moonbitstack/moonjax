// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Re-exported `Pytree` container flattening utilities.
pub fn[T : @spec.Pytree] flatten(x : T) -> (Array[@spec.Tensor], @spec.TreeDef) {
  @spec.tree_flatten(x)
}

///|
/// Reconstructs a `Pytree` from its `TreeDef` and replacement leaf slice.
pub fn[T : @spec.Pytree] unflatten(
  def : @spec.TreeDef,
  leaves : ArrayView[@spec.Tensor],
) -> T raise @spec.Refused {
  @spec.tree_unflatten(def, leaves)
}

///|
/// Extracts flat leaf array from a `Pytree`.
pub fn[T : @spec.Pytree] leaves(x : T) -> Array[@spec.Tensor] {
  @spec.tree_leaves(x)
}

///|
/// Maps `f` over every tensor leaf in a `Pytree`.
pub fn[T : @spec.Pytree] map(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : T,
) -> T raise @spec.Refused {
  @spec.tree_map(f, x)
}

///|
/// Reduces all leaves of a `Pytree` with a left fold accumulator.
pub fn[T : @spec.Pytree, A] reduce(
  x : T,
  init~ : A,
  f : (A, @spec.Tensor) -> A,
) -> A {
  let mut acc = init
  for leaf in @spec.tree_leaves(x) {
    acc = f(acc, leaf)
  }
  acc
}
