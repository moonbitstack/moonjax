// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
let next_var_id : Ref[Int32] = { val: 1, }

///|
/// Stateful reference-tracked variable slot (Flax NNX `Variable` equivalent).
/// Two slots holding the same `id` represent a shared/tied parameter reference.
pub struct VarRef[T] {
  id : Int32
  tag : String
  mut value : T
}

///|
/// Allocates a new `VarRef` with a globally unique reference identifier and role `tag`.
pub fn[T] VarRef::new(value : T, tag~ : String = "param") -> VarRef[T] {
  let id = next_var_id.val
  next_var_id.val = id + 1
  { id, tag, value, }
}

///|
/// Creates an alias pointing to the same underlying reference slot `id` (tied weights).
pub fn[T] VarRef::share(self : VarRef[T]) -> VarRef[T] {
  { id: self.id, tag: self.tag, value: self.value, }
}

///|
/// Returns the current value stored in this variable reference.
pub fn[T] VarRef::get(self : VarRef[T]) -> T {
  self.value
}

///|
/// Mutates the value stored in this variable reference in place.
pub fn[T] VarRef::set(self : VarRef[T], v : T) -> Unit {
  self.value = v
}

///|
/// Topology descriptor recording unique leaf reference slots and alias paths (Flax NNX `GraphDef`).
#derive(Eq, @debug.Debug)
pub(all) struct GraphDef {
  paths : Array[String]
  ref_ids : Array[Int32]
  tags : Array[String]
  unique_ids : Array[Int32]
  slot_of_path : Array[Int32]
}

///|
/// Deduplicated tensor leaf state paired with a `GraphDef`.
pub(all) struct GraphState {
  ids : Array[Int32]
  tags : Array[String]
  values : Array[@spec.Tensor]
}

///|
/// Number of deduplicated unique leaves (`<=` total path count; guarantees `|leaves| <= |refs|`).
pub fn GraphState::length(self : GraphState) -> Int32 {
  self.values.length()
}

///|
/// Splits a named array of `(path, VarRef[Tensor])` into a topology-preserving `(GraphDef, GraphState)`.
/// Shared `VarRef` IDs are deduplicated into a single leaf slot so tied weights never diverge across pure transforms.
pub fn split(
  refs : Array[(String, VarRef[@spec.Tensor])],
) -> (GraphDef, GraphState) {
  let paths : Array[String] = []
  let ref_ids : Array[Int32] = []
  let tags : Array[String] = []
  let unique_ids : Array[Int32] = []
  let unique_tags : Array[String] = []
  let values : Array[@spec.Tensor] = []
  let slot_of_path : Array[Int32] = []
  let seen : Map[Int32, Int32] = Map([])
  for item in refs {
    let (p, vr) = item
    paths.push(p)
    ref_ids.push(vr.id)
    tags.push(vr.tag)
    match seen.get(vr.id) {
      Some(slot) => slot_of_path.push(slot)
      None => {
        let slot = unique_ids.length()
        seen[vr.id] = slot
        unique_ids.push(vr.id)
        unique_tags.push(vr.tag)
        values.push(vr.value)
        slot_of_path.push(slot)
      }
    }
  }
  (
    { paths, ref_ids, tags, unique_ids, slot_of_path, },
    { ids: unique_ids.copy(), tags: unique_tags, values, },
  )
}

///|
/// Reconstructs `(path, VarRef[Tensor])` bindings from `(GraphDef, GraphState)`,
/// ensuring aliased paths share the exact same `VarRef` instance and reference ID.
pub fn merge(
  def : GraphDef,
  state : GraphState,
) -> Array[(String, VarRef[@spec.Tensor])] raise @spec.Refused {
  if state.values.length() != def.unique_ids.length() {
    raise @spec.InvalidArgument(
      "GraphState leaf count \{state.values.length()} != GraphDef unique slots \{def.unique_ids.length()}",
    )
  }
  let slots : Array[VarRef[@spec.Tensor]] = []
  for i = 0; i < def.unique_ids.length(); i = i + 1 {
    let tag = if i < state.tags.length() { state.tags[i] } else { "param" }
    slots.push({ id: def.unique_ids[i], tag, value: state.values[i], })
  }
  let out : Array[(String, VarRef[@spec.Tensor])] = []
  for i = 0; i < def.paths.length(); i = i + 1 {
    out.push((def.paths[i], slots[def.slot_of_path[i]]))
  }
  out
}

///|
/// Updates live `VarRef` slots in place from a transformed `GraphState`, keeping tied references synchronized.
pub fn update(
  refs : Array[(String, VarRef[@spec.Tensor])],
  state : GraphState,
) -> Unit raise @spec.Refused {
  let by_id : Map[Int32, @spec.Tensor] = Map([])
  for i = 0; i < state.ids.length(); i = i + 1 {
    by_id[state.ids[i]] = state.values[i]
  }
  for item in refs {
    match by_id.get(item.1.id) {
      Some(v) => item.1.set(v)
      None =>
        raise @spec.InvalidArgument(
          "missing VarRef id \{item.1.id} in GraphState",
        )
    }
  }
}

///|
/// Partitions a `GraphState` into `(matched_indices, rest_indices)` under a `TreeFilter`.
pub fn filter_state(
  def : GraphDef,
  state : GraphState,
  filter : TreeFilter,
) -> (Array[Int32], Array[Int32]) {
  let matched : Array[Int32] = []
  let rest : Array[Int32] = []
  for slot = 0; slot < state.values.length(); slot = slot + 1 {
    let mut hit = false
    for i = 0; i < def.slot_of_path.length(); i = i + 1 {
      if def.slot_of_path[i] == slot {
        let kp : KeyPath = { entries: [Attr(def.paths[i])], }
        if filter.matches(kp, def.tags[i]) {
          hit = true
          break
        }
      }
    }
    if hit {
      matched.push(slot)
    } else {
      rest.push(slot)
    }
  }
  (matched, rest)
}
