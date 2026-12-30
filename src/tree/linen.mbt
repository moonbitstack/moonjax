// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Immutable variable collection tree for Flax Linen pure-functional `init`/`apply`.
/// `aliases` maps a tied path to its canonical slot path so shared weights stay deduplicated
/// across Linen <-> NNX conversions.
pub struct FrozenVars {
  collections : Map[String, Map[String, @spec.Tensor]]
  aliases : Map[String, String]
}

///|
/// Creates an empty `FrozenVars` collection.
pub fn FrozenVars::new() -> FrozenVars {
  { collections: Map([]), aliases: Map([]), }
}

///|
/// Reads a variable tensor from `collection` at `name` (following alias redirections).
pub fn FrozenVars::get(
  self : FrozenVars,
  collection : String,
  name : String,
) -> @spec.Tensor? {
  let full = "\{collection}/\{name}"
  let target = self.aliases.get(full).unwrap_or(full)
  let slash = target.find("/")
  let (col, key) = match slash {
    Some(idx) => (target[:idx].to_owned(), target[idx + 1:].to_owned())
    None => (collection, name)
  }
  match self.collections.get(col) {
    Some(m) => m.get(key)
    None => None
  }
}

///|
/// Returns a copy of `FrozenVars` with `collection/name` set to `value`.
pub fn FrozenVars::with_var(
  self : FrozenVars,
  collection : String,
  name : String,
  value : @spec.Tensor,
) -> FrozenVars {
  let next_cols : Map[String, Map[String, @spec.Tensor]] = Map([])
  for k in self.collections.keys() {
    let inner : Map[String, @spec.Tensor] = Map([])
    let src = self.collections[k]
    for ik in src.keys() {
      inner[ik] = src[ik]
    }
    next_cols[k] = inner
  }
  match next_cols.get(collection) {
    Some(m) => m[name] = value
    None => {
      let m : Map[String, @spec.Tensor] = Map([])
      m[name] = value
      next_cols[collection] = m
    }
  }
  let next_aliases : Map[String, String] = Map([])
  for ak in self.aliases.keys() {
    next_aliases[ak] = self.aliases[ak]
  }
  { collections: next_cols, aliases: next_aliases, }
}

///|
/// Returns a list of `(collection, name, tensor)` canonical entries in sorted order.
pub fn FrozenVars::entries(
  self : FrozenVars,
) -> Array[(String, String, @spec.Tensor)] {
  let cols : Array[String] = []
  for c in self.collections.keys() {
    cols.push(c)
  }
  cols.sort()
  let out : Array[(String, String, @spec.Tensor)] = []
  for c in cols {
    let m = self.collections[c]
    let ks : Array[String] = []
    for k in m.keys() {
      ks.push(k)
    }
    ks.sort()
    for k in ks {
      out.push((c, k, m[k]))
    }
  }
  out
}

///|
/// Pure-functional Linen `Scope` supporting `param` and `variable` registration during `init`/`apply`.
pub struct Scope {
  initializing : Bool
  vars : Map[String, Map[String, @spec.Tensor]]
  aliases : Map[String, String]
}

///|
/// Creates a Linen `Scope` in initialization mode (`initializing = true`) or apply mode.
pub fn Scope::new(initializing~ : Bool = true, initial? : FrozenVars) -> Scope {
  let vars : Map[String, Map[String, @spec.Tensor]] = Map([])
  let aliases : Map[String, String] = Map([])
  match initial {
    Some(fv) => {
      for c in fv.collections.keys() {
        let m : Map[String, @spec.Tensor] = Map([])
        let src = fv.collections[c]
        for k in src.keys() {
          m[k] = src[k]
        }
        vars[c] = m
      }
      for a in fv.aliases.keys() {
        aliases[a] = fv.aliases[a]
      }
    }
    None => ()
  }
  { initializing, vars, aliases, }
}

///|
/// Retrieves or initializes a parameter in the `"params"` collection.
pub fn Scope::param(
  self : Scope,
  name : String,
  init_fn : () -> @spec.Tensor raise @spec.Refused,
) -> @spec.Tensor raise @spec.Refused {
  self.variable("params", name, init_fn)
}

///|
/// Retrieves or initializes a tensor variable in the specified `collection`.
pub fn Scope::variable(
  self : Scope,
  collection : String,
  name : String,
  init_fn : () -> @spec.Tensor raise @spec.Refused,
) -> @spec.Tensor raise @spec.Refused {
  let full = "\{collection}/\{name}"
  let target = self.aliases.get(full).unwrap_or(full)
  let (col, key) = match target.find("/") {
    Some(idx) => (target[:idx].to_owned(), target[idx + 1:].to_owned())
    None => (collection, name)
  }
  match self.vars.get(col) {
    Some(m) =>
      match m.get(key) {
        Some(t) => return t
        None => ()
      }
    None => ()
  }
  if !self.initializing {
    raise @spec.InvalidArgument("missing Linen variable \{col}/\{key}")
  }
  let v = init_fn()
  match self.vars.get(col) {
    Some(m) => m[key] = v
    None => {
      let m : Map[String, @spec.Tensor] = Map([])
      m[key] = v
      self.vars[col] = m
    }
  }
  v
}

///|
/// Declares that `collection/alias_name` shares the same parameter slot as `collection/target_name`.
pub fn Scope::tie(
  self : Scope,
  collection : String,
  alias_name : String,
  target_name : String,
) -> Unit {
  self.aliases["\{collection}/\{alias_name}"] = "\{collection}/\{target_name}"
}

///|
/// Freezes the scope's collected variables into an immutable `FrozenVars` tree.
pub fn Scope::freeze(self : Scope) -> FrozenVars {
  { collections: self.vars, aliases: self.aliases, }
}

///|
/// Runs a Linen-style pure `init` closure and returns the initialized `FrozenVars`.
pub fn linen_init(
  f : (Scope) -> Unit raise @spec.Refused,
) -> FrozenVars raise @spec.Refused {
  let scope = Scope::new(initializing=true)
  f(scope)
  scope.freeze()
}

///|
/// Runs a Linen-style pure `apply` closure against `vars`, returning `(output, updated_vars)`.
pub fn[Out] linen_apply(
  vars : FrozenVars,
  f : (Scope) -> Out raise @spec.Refused,
) -> (Out, FrozenVars) raise @spec.Refused {
  let scope = Scope::new(initializing=false, initial=vars)
  let out = f(scope)
  (out, scope.freeze())
}

///|
/// Zero-copy bridge from Linen `FrozenVars` to NNX `(path, VarRef[Tensor])` bindings,
/// preserving tied-weight aliases as shared `VarRef` instances.
pub fn linen_to_nnx(vars : FrozenVars) -> Array[(String, VarRef[@spec.Tensor])] {
  let refs : Array[(String, VarRef[@spec.Tensor])] = []
  let by_key : Map[String, VarRef[@spec.Tensor]] = Map([])
  for entry in vars.entries() {
    let (col, name, t) = entry
    let tag = if col == "params" { "param" } else { col }
    let vr = VarRef::new(t, tag~)
    let full = "\{col}/\{name}"
    by_key[full] = vr
    refs.push((full, vr))
  }
  let alias_keys : Array[String] = []
  for ak in vars.aliases.keys() {
    alias_keys.push(ak)
  }
  alias_keys.sort()
  for ak in alias_keys {
    let target = vars.aliases[ak]
    match by_key.get(target) {
      Some(vr) => refs.push((ak, vr.share()))
      None => ()
    }
  }
  refs
}

///|
/// Zero-copy bridge from NNX `(path, VarRef[Tensor])` bindings to Linen `FrozenVars`,
/// deduplicating tied `VarRef` aliases into canonical `aliases` entries.
pub fn nnx_to_linen(refs : Array[(String, VarRef[@spec.Tensor])]) -> FrozenVars {
  let cols : Map[String, Map[String, @spec.Tensor]] = Map([])
  let aliases : Map[String, String] = Map([])
  let seen : Map[Int32, String] = Map([])
  for item in refs {
    let (path, vr) = item
    let (col, key) = match path.find("/") {
      Some(idx) => (path[:idx].to_owned(), path[idx + 1:].to_owned())
      None => {
        let c = if vr.tag == "param" { "params" } else { vr.tag }
        (c, path)
      }
    }
    let full = "\{col}/\{key}"
    match seen.get(vr.id) {
      Some(canon) => aliases[full] = canon
      None => {
        seen[vr.id] = full
        match cols.get(col) {
          Some(m) => m[key] = vr.cell.val
          None => {
            let m : Map[String, @spec.Tensor] = Map([])
            m[key] = vr.cell.val
            cols[col] = m
          }
        }
      }
    }
  }
  { collections: cols, aliases, }
}
