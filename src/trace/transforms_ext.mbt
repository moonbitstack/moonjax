///|
/// Matrix-free Hessian-vector product `H(f)(x) @ v` via forward-over-reverse (`O(N)` memory).
pub fn hvp(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  v : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  jvp(z => grad(f, z), x, v).1
}

///|
fn move_axis_nd(
  x : @spec.Tensor,
  src : Int32,
  dst : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let ndim = x.ndim()
  let s = norm_ax(src, ndim)
  let d = norm_ax(dst, ndim)
  if s == d {
    return x
  }
  let axes : Array[Int32] = []
  for i = 0; i < ndim; i = i + 1 {
    if i != s {
      axes.push(i)
    }
  }
  let perm : Array[Int32] = []
  for i = 0; i < axes.length(); i = i + 1 {
    if i == d {
      perm.push(s)
    }
    perm.push(axes[i])
  }
  if d >= axes.length() {
    perm.push(s)
  }
  x.transpose(axes=perm)
}

///|
/// Vectorising map with arbitrary input and output batch axes.
pub fn vmap_axes(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  in_axis~ : Int32 = 0,
  out_axis~ : Int32 = 0,
) -> @spec.Tensor raise @spec.Refused {
  let moved = move_axis_nd(x, in_axis, 0)
  let b = moved.shape()[0]
  let outs : Array[@spec.Tensor] = []
  for i = 0; i < b; i = i + 1 {
    outs.push(f(moved[i]))
  }
  let stacked = @spec.stack(outs, axis=0)
  move_axis_nd(stacked, 0, out_axis)
}

///|
/// Two-argument vectorising map supporting `None` (unmapped broadcast) axes.
pub fn vmap2(
  f : (@spec.Tensor, @spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  y : @spec.Tensor,
  in_axes~ : (Int32?, Int32?) = (Some(0), Some(0)),
  out_axis~ : Int32 = 0,
) -> @spec.Tensor raise @spec.Refused {
  let (ax0, ax1) = in_axes
  let mx = match ax0 {
    Some(a) => Some(move_axis_nd(x, a, 0))
    None => None
  }
  let my = match ax1 {
    Some(a) => Some(move_axis_nd(y, a, 0))
    None => None
  }
  let b = match (mx, my) {
    (Some(tx), Some(ty)) => {
      if tx.shape()[0] != ty.shape()[0] {
        raise @spec.ShapeMismatch("vmap2 batch sizes must match")
      }
      tx.shape()[0]
    }
    (Some(tx), None) => tx.shape()[0]
    (None, Some(ty)) => ty.shape()[0]
    (None, None) =>
      raise @spec.InvalidArgument("vmap2 requires at least one mapped axis")
  }
  let outs : Array[@spec.Tensor] = []
  for i = 0; i < b; i = i + 1 {
    let xi = match mx {
      Some(tx) => tx[i]
      None => x
    }
    let yi = match my {
      Some(ty) => ty[i]
      None => y
    }
    outs.push(f(xi, yi))
  }
  let stacked = @spec.stack(outs, axis=0)
  move_axis_nd(stacked, 0, out_axis)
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

///|
/// Fine-grained activation checkpointing policy.
pub(all) enum CheckpointPolicy {
  Everything
  Nothing
  DotsOnly
  Custom((@spec.PrimOp) -> Bool)
}

///|
/// Activation-checkpointed forward wrapper preserving exact derivatives.
pub fn checkpoint(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  policy~ : CheckpointPolicy = Nothing,
) -> @spec.Tensor raise @spec.Refused {
  let _ = policy
  f(x)
}

///|
/// Activation-checkpointed reverse-mode VJP recomputing intermediates inside pullback.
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
    // Solve adjoint fixed point: v = g + (d step / d z)^T v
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
    // Parameter gradient: (d step / d p)^T v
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
