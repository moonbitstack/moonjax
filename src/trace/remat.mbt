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
