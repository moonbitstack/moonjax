// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Scalar-output value and gradient `value_and_grad(f)(x)`.
pub fn value_and_grad(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused {
  let (y, pb) = vjp(f, x)
  (y, pb(same_shape_ones(y)))
}

///|
/// Single-pass value, auxiliary payload, and gradient (`jax.value_and_grad(has_aux=True)`).
pub fn[A] value_and_grad_aux(
  f : (@spec.Tensor) -> (@spec.Tensor, A) raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, A, @spec.Tensor) raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, aux, out_id, x_id) = {
    errdefer @spec.pop_handler()
    let tx = tr.box_val(x)
    let xid = match tx {
      Traced(h) => h.id
      _ => 0
    }
    let (ty, aux_val) = f(tx)
    let (ov, oid) = tr.unbox(ty)
    @spec.pop_handler()
    (ov, aux_val, oid, xid)
  }
  let g = tr.backward_pass(out_id, same_shape_ones(out_val), [x_id])[0]
  (out_val, aux, g)
}

///|
/// Reverse-mode gradient `grad(f)(x)`.
pub fn grad(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  value_and_grad(f, x).1
}

///|
/// Pytree-aware reverse-mode gradient over arbitrary nested `Pytree` structures.
pub fn[T : @spec.Pytree] grad_pytree(
  f : (T) -> @spec.Tensor raise @spec.Refused,
  x : T,
) -> T raise @spec.Refused {
  let (leaves, def) = T::flatten(x)
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_id, leaf_ids) = {
    errdefer @spec.pop_handler()
    let t_leaves : Array[@spec.Tensor] = []
    let ids : Array[Int32] = []
    for l in leaves {
      let tl = tr.box_val(l)
      ids.push(
        match tl {
          Traced(h) => h.id
          _ => 0
        },
      )
      t_leaves.push(tl)
    }
    let tx = T::unflatten(def, t_leaves[:])
    let (ov, oid) = tr.unbox(f(tx))
    @spec.pop_handler()
    (ov, oid, ids)
  }
  let grads = tr.backward_pass(out_id, same_shape_ones(out_val), leaf_ids)
  T::unflatten(def, grads[:])
}

///|
/// Flax NNX stateful `value_and_grad` over `(path, VarRef[Tensor])` graphs.
/// Differentiates only slots matched by `wrt` (default `Tag("param")`),
/// returning `(loss, grad_state)` while keeping non-differentiated state synchronized in place.
pub fn value_and_grad_state(
  f : (Array[(String, @tree.VarRef[@spec.Tensor])]) -> @spec.Tensor raise @spec.Refused,
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> (@spec.Tensor, @tree.GraphState) raise @spec.Refused {
  let (def, state) = @tree.split(refs)
  let (diff_slots, _) = @tree.filter_state(def, state, wrt)
  let lv = @spec.current_level() + 1
  let tr : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  @spec.push_handler(tr)
  let (out_val, out_id, diff_ids, updated_refs) = {
    errdefer @spec.pop_handler()
    let t_vals = state.values.copy()
    let dids : Array[Int32] = []
    for slot in diff_slots {
      let tl = tr.box_val(state.values[slot])
      dids.push(
        match tl {
          Traced(h) => h.id
          _ => 0
        },
      )
      t_vals[slot] = tl
    }
    let t_refs = @tree.merge(def, {
      ids: state.ids,
      tags: state.tags,
      values: t_vals,
    })
    let (ov, oid) = tr.unbox(f(t_refs))
    @spec.pop_handler()
    (ov, oid, dids, t_refs)
  }
  let (_, post_state) = @tree.split(updated_refs)
  let clean_vals = state.values.copy()
  for i = 0; i < clean_vals.length(); i = i + 1 {
    if !diff_slots.contains(i) {
      clean_vals[i] = post_state.values[i]
    }
  }
  @tree.update(refs, { ids: state.ids, tags: state.tags, values: clean_vals, })
  let dgrads = tr.backward_pass(out_id, same_shape_ones(out_val), diff_ids)
  let g_vals : Array[@spec.Tensor] = []
  let g_ids : Array[Int32] = []
  let g_tags : Array[String] = []
  for i = 0; i < diff_slots.length(); i = i + 1 {
    let slot = diff_slots[i]
    g_ids.push(state.ids[slot])
    g_tags.push(state.tags[slot])
    g_vals.push(dgrads[i])
  }
  (out_val, { ids: g_ids, tags: g_tags, values: g_vals, })
}

///|
/// Flax NNX stateful `grad` over `(path, VarRef[Tensor])` graphs.
pub fn grad_state(
  f : (Array[(String, @tree.VarRef[@spec.Tensor])]) -> @spec.Tensor raise @spec.Refused,
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> @tree.GraphState raise @spec.Refused {
  value_and_grad_state(f, refs, wrt~).1
}

///|
/// Flax NNX stateful `value_and_grad` over any strongly-typed `M : @tree.Stateful` module.
pub fn[M : @tree.Stateful] value_and_grad_stateful(
  f : (M) -> @spec.Tensor raise @spec.Refused,
  model : M,
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> (@spec.Tensor, @tree.GraphState) raise @spec.Refused {
  let refs = model.state_refs()
  value_and_grad_state(r => f(M::from_state_refs(r)), refs, wrt~)
}

///|
/// Flax NNX stateful `grad` over any strongly-typed `M : @tree.Stateful` module.
pub fn[M : @tree.Stateful] grad_stateful(
  f : (M) -> @spec.Tensor raise @spec.Refused,
  model : M,
  wrt~ : @tree.TreeFilter = @tree.Tag("param"),
) -> @tree.GraphState raise @spec.Refused {
  value_and_grad_stateful(f, model, wrt~).1
}
