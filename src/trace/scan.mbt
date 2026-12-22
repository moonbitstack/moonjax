// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Differentiable conditional `cond(pred, on_true, on_false, x)`.
pub fn cond(
  pred : Bool,
  on_true : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  on_false : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  if pred {
    on_true(x)
  } else {
    on_false(x)
  }
}

///|
/// Multi-way differentiable branch selector (`jax.lax.switch`), clamping `index` to `[0, len-1]`.
pub fn switch(
  index : Int32,
  branches : Array[(@spec.Tensor) -> @spec.Tensor raise @spec.Refused],
  operand : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  if branches.is_empty() {
    raise @spec.InvalidArgument("switch requires at least one branch")
  }
  let idx = if index < 0 {
    0
  } else if index >= branches.length() {
    branches.length() - 1
  } else {
    index
  }
  branches[idx](operand)
}

///|
/// Bounded differentiable loop `fori_loop(lower, upper, body, init)`.
pub fn fori_loop(
  lower : Int32,
  upper : Int32,
  body : (Int32, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  init : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let mut carry = init
  for i = lower; i < upper; i = i + 1 {
    carry = body(i, carry)
  }
  carry
}

///|
/// Differentiable `while_loop(cond_fn, body_fn, init)`.
pub fn while_loop(
  cond_fn : (@spec.Tensor) -> Bool raise @spec.Refused,
  body_fn : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  init : @spec.Tensor,
  max_iter~ : Int32 = 10000,
) -> @spec.Tensor raise @spec.Refused {
  let mut state = init
  let mut it = 0
  while it < max_iter && cond_fn(state) {
    state = body_fn(state)
    it = it + 1
  }
  state
}

///|
/// Differentiable `scan(step, init, xs)` over a sequence of tensors.
pub fn scan(
  step : (@spec.Tensor, @spec.Tensor) -> (@spec.Tensor, @spec.Tensor) raise @spec.Refused,
  init : @spec.Tensor,
  xs : Array[@spec.Tensor],
) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
  let mut carry = init
  let ys : Array[@spec.Tensor] = []
  for x in xs {
    let (next_carry, y) = step(carry, x)
    carry = next_carry
    ys.push(y)
  }
  (carry, ys)
}

///|
/// Pytree-aware `scan` supporting structured carries and per-step outputs.
pub fn[C, X, Y] scan_pytree(
  step : (C, X) -> (C, Y) raise @spec.Refused,
  init : C,
  xs : Array[X],
) -> (C, Array[Y]) raise @spec.Refused {
  let mut carry = init
  let ys : Array[Y] = []
  for x in xs {
    let (next_carry, y) = step(carry, x)
    carry = next_carry
    ys.push(y)
  }
  (carry, ys)
}

///|
/// Segmented checkpointed reverse scan reducing activation memory from `O(L)` to `O(L / chunk + chunk)`.
/// Returns `(final_carry, saved_checkpoints_count)` alongside exact gradient through `custom_vjp`.
pub fn scan_ckpt(
  step : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  init : @spec.Tensor,
  xs : Array[@spec.Tensor],
  chunk~ : Int32 = 32,
) -> (@spec.Tensor, Int32) raise @spec.Refused {
  let csz = if chunk <= 0 { 1 } else { chunk }
  let n = xs.length()
  let mut saved = 0
  let out = @spec.custom_vjp(
    ins => {
      let mut carry = ins[0]
      let ckpts : Array[@spec.Tensor] = []
      for i = 0; i < n; i = i + 1 {
        if i % csz == 0 {
          ckpts.push(carry)
        }
        carry = step(carry, xs[i])
      }
      saved = ckpts.length()
      (carry, ckpts)
    },
    (ckpts, g_final) => {
      let mut g = g_final
      let num_chunks = ckpts.length()
      let mut ci = num_chunks - 1
      while ci >= 0 {
        let start = ci * csz
        let end = if start + csz < n { start + csz } else { n }
        let mut c = ckpts[ci]
        let local_states : Array[@spec.Tensor] = [c]
        for j = start; j < end - 1; j = j + 1 {
          c = step(c, xs[j])
          local_states.push(c)
        }
        let mut k = end - 1
        while k >= start {
          let st = local_states[k - start]
          let (_, pb) = vjp(s => step(s, xs[k]), st)
          g = pb(g)
          k = k - 1
        }
        ci = ci - 1
      }
      [g]
    },
    [init],
  )
  (out, saved)
}

///|
/// Parallel `O(log L)` Blelloch-style inclusive associative prefix scan.
/// Composes directly with `grad`, `jvp`, and `vjp`.
pub fn associative_scan(
  combine : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  elems : Array[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  let n = elems.length()
  if n <= 1 {
    return elems.copy()
  }
  let mut cur = elems.copy()
  let mut offset = 1
  while offset < n {
    let next = cur.copy()
    for i = offset; i < n; i = i + 1 {
      next[i] = combine(cur[i - offset], cur[i])
    }
    cur = next
    offset = offset * 2
  }
  cur
}
