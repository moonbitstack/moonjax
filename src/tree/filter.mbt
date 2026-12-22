// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Single navigation step along a `Pytree` path.
#derive(Eq, @debug.Debug)
pub(all) enum KeyEntry {
  Attr(String)
  Index(Int32)
  Key(String)
}

///|
/// Full path identifying a leaf inside a nested `Pytree` or `GraphState`.
#derive(Eq, @debug.Debug)
pub(all) struct KeyPath {
  entries : Array[KeyEntry]
}

///|
/// Renders a `KeyPath` as a dotted diagnostic string (e.g. `encoder.layers[0].weight`).
pub fn KeyPath::to_string(self : KeyPath) -> String {
  let parts : Array[String] = []
  for e in self.entries {
    match e {
      Attr(s) => parts.push(s)
      Index(i) => parts.push("[\{i}]")
      Key(k) => parts.push("[\{k}]")
    }
  }
  parts.join(".")
}

///|
/// Boolean algebra predicate filter over `(KeyPath, tag)` pairs (Flax NNX `Filter` style).
pub(all) enum TreeFilter {
  All
  None_
  Tag(String)
  PathPrefix(String)
  Any(Array[TreeFilter])
  Both(Array[TreeFilter])
  Not(TreeFilter)
  Custom((KeyPath, String) -> Bool)
}

///|
/// Evaluates whether this filter matches `(path, tag)`.
pub fn TreeFilter::matches(
  self : TreeFilter,
  path : KeyPath,
  tag : String,
) -> Bool {
  match self {
    All => true
    None_ => false
    Tag(t) => tag == t
    PathPrefix(p) => path.to_string().has_prefix(p)
    Any(fs) => fs.iter().any(fn(f) { f.matches(path, tag) })
    Both(fs) => fs.iter().all(fn(f) { f.matches(path, tag) })
    Not(f) => !f.matches(path, tag)
    Custom(pred) => pred(path, tag)
  }
}

///|
/// Conjunction of two `TreeFilter` predicates (`a & b`).
pub impl BitAnd for TreeFilter with fn land(self, other) {
  Both([self, other])
}

///|
/// Disjunction of two `TreeFilter` predicates (`a | b`).
pub impl BitOr for TreeFilter with fn lor(self, other) {
  Any([self, other])
}

///|
/// Negates a `TreeFilter` predicate.
pub fn TreeFilter::negate(self : TreeFilter) -> TreeFilter {
  Not(self)
}

///|
fn collect_paths(
  def : @spec.TreeDef,
  prefix : Array[KeyEntry],
  out : Array[KeyPath],
) -> Unit {
  match def {
    @spec.Leaf => out.push({ entries: prefix.copy(), })
    @spec.Node(kind~, keys~, children~) =>
      for i = 0; i < children.length(); i = i + 1 {
        let next = prefix.copy()
        if kind == "map" && i < keys.length() {
          next.push(Key(keys[i]))
        } else if i < keys.length() && keys[i] != "" {
          next.push(Attr(keys[i]))
        } else {
          next.push(Index(i))
        }
        collect_paths(children[i], next, out)
      }
  }
}

///|
/// Flattens a `Pytree` returning `(path, leaf)` pairs alongside its `TreeDef`.
pub fn[T : @spec.Pytree] flatten_path(
  x : T,
) -> (Array[(KeyPath, @spec.Tensor)], @spec.TreeDef) {
  let (ls, def) = @spec.tree_flatten(x)
  let paths : Array[KeyPath] = []
  collect_paths(def, [], paths)
  let pairs = Array::makei(ls.length(), fn(i) { (paths[i], ls[i]) })
  (pairs, def)
}

///|
/// Maps `f(path, leaf)` over every leaf in a `Pytree`.
pub fn[T : @spec.Pytree] map_path(
  f : (KeyPath, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : T,
) -> T raise @spec.Refused {
  let (pairs, def) = flatten_path(x)
  let mapped : Array[@spec.Tensor] = []
  for pair in pairs {
    mapped.push(f(pair.0, pair.1))
  }
  @spec.tree_unflatten(def, mapped[:])
}

///|
/// Partitions a tagged `Map[String, (String, @spec.Tensor)]` state by `TreeFilter` into `(matched, rest)`.
pub fn partition(
  entries : Array[(KeyPath, String, @spec.Tensor)],
  filter : TreeFilter,
) -> (
  Array[(KeyPath, String, @spec.Tensor)],
  Array[(KeyPath, String, @spec.Tensor)],
) {
  let matched : Array[(KeyPath, String, @spec.Tensor)] = []
  let rest : Array[(KeyPath, String, @spec.Tensor)] = []
  for e in entries {
    if filter.matches(e.0, e.1) {
      matched.push(e)
    } else {
      rest.push(e)
    }
  }
  (matched, rest)
}

///|
/// Recombines disjoint partitioned state slices into a single ordered entry list.
pub fn combine(
  a : Array[(KeyPath, String, @spec.Tensor)],
  b : Array[(KeyPath, String, @spec.Tensor)],
) -> Array[(KeyPath, String, @spec.Tensor)] {
  let out = a.copy()
  for e in b {
    out.push(e)
  }
  out
}
