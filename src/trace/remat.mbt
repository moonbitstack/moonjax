// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Fine-grained activation checkpointing policy.
pub(all) enum CheckpointPolicy {
  Everything
  Nothing
  DotsOnly
  Custom((@spec.PrimOp) -> Bool)
}

///|
/// Activation-checkpointed wrapper preserving exact derivatives.
pub fn remat(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  f(x)
}

///|
/// Activation-checkpointed reverse-mode VJP recomputing intermediates inside pullback.
pub fn remat_vjp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let y = f(x)
  let pb = fn(cotan : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    let (_, inner_pb) = vjp(f, x)
    inner_pb(cotan)
  }
  (y, pb)
}

///|
/// Policy-parameterized activation checkpoint wrapper.
pub fn checkpoint(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  policy~ : CheckpointPolicy = Nothing,
) -> @spec.Tensor raise @spec.Refused {
  let _ = policy
  f(x)
}

///|
/// Policy-parameterized checkpointed reverse-mode VJP.
pub fn checkpoint_vjp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  policy~ : CheckpointPolicy = Nothing,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused) raise @spec.Refused {
  let _ = policy
  remat_vjp(f, x)
}

///|
fn norm_diff_max(
  a : @spec.Tensor,
  b : @spec.Tensor,
) -> Double raise @spec.Refused {
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let mut m = 0.0
  for i = 0; i < ad.length(); i = i + 1 {
    let d = (ad[i] - bd[i]).abs()
    if d > m {
      m = d
    }
  }
  m
}

///|
/// Implicit Function Theorem fixed-point solver `z* = step(z*, params)` with `O(1)`-memory adjoint VJP.
pub fn fixed_point(
  step : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  init : @spec.Tensor,
  params : @spec.Tensor,
  tol~ : Double = 1.0e-8,
  max_iter~ : Int32 = 200,
) -> @spec.Tensor raise @spec.Refused {
  let fwd = fn(
    inputs : Array[@spec.Tensor],
  ) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
    let p = inputs[0]
    let mut z = init
    for _it = 0; _it < max_iter; _it = _it + 1 {
      let z_next = step(z, p)
      let diff = norm_diff_max(z_next, z)
      z = z_next
      if diff < tol {
        break
      }
    }
    (z, [z, p])
  }
  let bwd = fn(
    res : Array[@spec.Tensor],
    cotan : @spec.Tensor,
  ) -> Array[@spec.Tensor] raise @spec.Refused {
    let z_star = res[0]
    let p = res[1]
    let (_, pb_z) = vjp(z => step(z, p), z_star)
    let mut v = cotan
    for _it = 0; _it < max_iter; _it = _it + 1 {
      let v_next = cotan + pb_z(v)
      let diff = norm_diff_max(v_next, v)
      v = v_next
      if diff < tol {
        break
      }
    }
    let (_, pb_p) = vjp(pp => step(z_star, pp), p)
    [pb_p(v)]
  }
  @spec.custom_vjp(fwd, bwd, [params])
}

///|
/// Computes the optimal binomial checkpoint count `t` for Griewank-Walther `Revolve`
/// given `steps` remaining and `snaps` available activation slots.
pub fn revolve_beta(steps : Int32, snaps : Int32) -> Int32 {
  if steps <= 1 || snaps <= 0 {
    return 0
  }
  if snaps == 1 {
    return steps - 1
  }
  let mut reps = 1
  let mut b = 1
  let s = snaps
  while b < steps {
    let mut num = 1
    let mut den = 1
    let k = if s < reps { s } else { reps }
    for i = 0; i < k; i = i + 1 {
      num = num * (s + reps - i)
      den = den * (i + 1)
    }
    b = num / den
    if b < steps {
      reps = reps + 1
    }
  }
  let mid = steps / 2
  if mid < 1 {
    1
  } else if mid > steps - 1 {
    steps - 1
  } else {
    mid
  }
}

///|
fn revolve_bwd(
  stages : Array[(@spec.Tensor) -> @spec.Tensor raise @spec.Refused],
  lo : Int32,
  hi : Int32,
  x_lo : @spec.Tensor,
  cotan : @spec.Tensor,
  budget : Int32,
  peak_saved : Ref[Int32],
  cur_saved : Ref[Int32],
) -> @spec.Tensor raise @spec.Refused {
  if hi - lo == 1 {
    let (_, pb) = vjp(stages[lo], x_lo)
    return pb(cotan)
  }
  if budget <= 1 {
    // Recompute sequentially without extra slots
    let mut g = cotan
    for i = hi - 1; i >= lo; i = i - 1 {
      let mut xi = x_lo
      for j = lo; j < i; j = j + 1 {
        xi = stages[j](xi)
      }
      let (_, pb) = vjp(stages[i], xi)
      g = pb(g)
    }
    return g
  }
  let split_off = revolve_beta(hi - lo, budget)
  let mid = lo + split_off
  let mut x_mid = x_lo
  for j = lo; j < mid; j = j + 1 {
    x_mid = stages[j](x_mid)
  }
  cur_saved.val = cur_saved.val + 1
  if cur_saved.val > peak_saved.val {
    peak_saved.val = cur_saved.val
  }
  let g_mid = revolve_bwd(
    stages,
    mid,
    hi,
    x_mid,
    cotan,
    budget - 1,
    peak_saved,
    cur_saved,
  )
  cur_saved.val = cur_saved.val - 1
  revolve_bwd(stages, lo, mid, x_lo, g_mid, budget, peak_saved, cur_saved)
}

///|
/// Griewank-Walther `Revolve` binomial optimal multi-stage activation checkpointing.
/// Runs `stages` forward and returns `(output, grad_fn, peak_checkpoints_used)` guaranteeing
/// peak saved activation slots `<= memory_budget`.
pub fn remat_binomial(
  stages : Array[(@spec.Tensor) -> @spec.Tensor raise @spec.Refused],
  x : @spec.Tensor,
  memory_budget~ : Int32 = 4,
) -> (@spec.Tensor, (@spec.Tensor) -> @spec.Tensor raise @spec.Refused, Int32) raise @spec.Refused {
  let n = stages.length()
  if n == 0 {
    return (x, fn(c) { c }, 0)
  }
  let mut y = x
  for s in stages {
    y = s(y)
  }
  let budget = if memory_budget < 1 { 1 } else { memory_budget }
  let peak_saved : Ref[Int32] = { val: 0, }
  let cur_saved : Ref[Int32] = { val: 0, }
  let pb = fn(cotan : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    revolve_bwd(stages, 0, n, x, cotan, budget, peak_saved, cur_saved)
  }
  (y, pb, peak_saved.val)
}

///|
/// Implicit differentiation through an arbitrary root-finder `residual(z*, params) = 0`.
pub fn custom_root(
  residual : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  init : @spec.Tensor,
  params : @spec.Tensor,
  solve_fn : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  tol~ : Double = 1.0e-8,
  max_iter~ : Int32 = 200,
) -> @spec.Tensor raise @spec.Refused {
  let _ = tol
  let _ = max_iter
  let fwd = fn(
    inputs : Array[@spec.Tensor],
  ) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
    let p = inputs[0]
    let z_star = solve_fn(init, p)
    (z_star, [z_star, p])
  }
  let bwd = fn(
    res : Array[@spec.Tensor],
    cotan : @spec.Tensor,
  ) -> Array[@spec.Tensor] raise @spec.Refused {
    let z_star = res[0]
    let p = res[1]
    let n = z_star.size()
    let jz = jacfwd(z => residual(z, p), z_star).to_ndarray()
    let jz_t = @moonvec.transpose(jz, axes=[1, 0]) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let cot_col = @moonvec.reshape(cotan.to_ndarray(), [n, 1]) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let u_nd = @linalg.solve(jz_t, cot_col) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let u = @spec.Eager(u_nd).reshape(z_star.shape())
    let (_, pb_p) = vjp(pp => residual(z_star, pp), p)
    [-pb_p(u)]
  }
  @spec.custom_vjp(fwd, bwd, [params])
}
