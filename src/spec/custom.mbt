// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Registered closure pair implementing a custom reverse-mode VJP rule.
pub struct CustomVjpEntry {
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused
}

///|
/// Registered closure pair implementing a custom forward-mode JVP rule.
pub struct CustomJvpEntry {
  fwd : (Array[Tensor]) -> Tensor raise Refused
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused
}

///|
let custom_vjp_entries : Array[CustomVjpEntry] = []

///|
let custom_jvp_entries : Array[CustomJvpEntry] = []

///|
/// Looks up a registered `custom_vjp` rule by numeric identifier.
pub fn lookup_custom_vjp(id : Int32) -> CustomVjpEntry raise Refused {
  if id < 0 || id >= custom_vjp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_vjp id \{id}")
  }
  custom_vjp_entries[id]
}

///|
/// Looks up a registered `custom_jvp` rule by numeric identifier.
pub fn lookup_custom_jvp(id : Int32) -> CustomJvpEntry raise Refused {
  if id < 0 || id >= custom_jvp_entries.length() {
    raise UnsupportedPrimitive("unknown custom_jvp id \{id}")
  }
  custom_jvp_entries[id]
}

///|
/// Closure-based custom reverse-mode differentiation rule (composable with `grad`/`vjp`/`Tape`).
pub fn custom_vjp(
  fwd : (Array[Tensor]) -> (Tensor, Array[Tensor]) raise Refused,
  bwd : (Array[Tensor], Tensor) -> Array[Tensor] raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_vjp_entries.length()
  custom_vjp_entries.push({ fwd, bwd, })
  dispatch_prim(CustomVjp(id~), inputs)
}

///|
/// Closure-based custom forward-mode differentiation rule (composable with `jvp`/`jacfwd`).
pub fn custom_jvp(
  fwd : (Array[Tensor]) -> Tensor raise Refused,
  jvp_fn : (Array[Tensor], Array[Tensor]) -> (Tensor, Tensor) raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let id = custom_jvp_entries.length()
  custom_jvp_entries.push({ fwd, jvp_fn, })
  dispatch_prim(CustomJvp(id~), inputs)
}

///|
/// Pytree-aware custom VJP carrying arbitrary `Pytree` residuals across transforms.
pub fn[R : Pytree] custom_vjp_tree(
  fwd : (Array[Tensor]) -> (Tensor, R) raise Refused,
  bwd : (R, Tensor) -> Array[Tensor] raise Refused,
  inputs : Array[Tensor],
) -> Tensor raise Refused {
  let def_ref : Ref[TreeDef?] = { val: None, }
  custom_vjp(
    ins => {
      let (y, res) = fwd(ins)
      let (leaves, def) = R::flatten(res)
      def_ref.val = Some(def)
      (y, leaves)
    },
    (res_leaves, g) => {
      let def = match def_ref.val {
        Some(d) => d
        None => raise TraceEscape("custom_vjp_tree missing residual TreeDef")
      }
      let res = R::unflatten(def, res_leaves[:])
      bwd(res, g)
    },
    inputs,
  )
}
