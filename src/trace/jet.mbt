// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn binom(n : Int32, k : Int32) -> Double {
  if k < 0 || k > n {
    return 0.0
  }
  let mut r = 1.0
  let kk = if k < n - k { k } else { n - k }
  for i = 0; i < kk; i = i + 1 {
    r = r * (n - i).to_double() / (i + 1).to_double()
  }
  r
}

///|
priv struct JetTrace {
  lv : Int32
  order : Int32
  mut next_id : Int32
  jets : Map[Int32, Array[@spec.Tensor]]
}

///|
fn JetTrace::box_jet(
  self : JetTrace,
  coeffs : Array[@spec.Tensor],
) -> @spec.Tensor {
  let id = self.next_id
  self.next_id = self.next_id + 1
  self.jets[id] = coeffs
  @spec.Traced({ id, level: self.lv, aval: coeffs[0].aval(), })
}

///|
fn JetTrace::unbox(
  self : JetTrace,
  t : @spec.Tensor,
) -> Array[@spec.Tensor] raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.jets.get(h.id) {
        Some(cs) => cs
        None => raise @spec.TraceEscape("missing jet node \{h.id}")
      }
    other => {
      let cs : Array[@spec.Tensor] = [other]
      for _m = 1; _m <= self.order; _m = _m + 1 {
        cs.push(same_shape_zeros(other))
      }
      cs
    }
  }
}

///|
impl @spec.TraceHandler for JetTrace with fn level(self) {
  self.lv
}

///|
fn jet_prim(
  op : @spec.PrimOp,
  args : Array[Array[@spec.Tensor]],
  order : Int32,
) -> Array[@spec.Tensor] raise @spec.Refused {
  let k = order
  let out : Array[@spec.Tensor] = []
  match op {
    Add =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m] + args[1][m])
      }
    Sub =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m] - args[1][m])
      }
    Neg =>
      for m = 0; m <= k; m = m + 1 {
        out.push(-args[0][m])
      }
    Mul =>
      for m = 0; m <= k; m = m + 1 {
        let mut acc = args[0][0] * args[1][m]
        for j = 1; j <= m; j = j + 1 {
          acc = acc +
            @spec.Tensor::scalar(binom(m, j)) * args[0][j] * args[1][m - j]
        }
        out.push(acc)
      }
    Div =>
      for m = 0; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j <= m; j = j + 1 {
          acc = acc -
            @spec.Tensor::scalar(binom(m, j)) * args[1][j] * out[m - j]
        }
        out.push(acc / args[1][0])
      }
    Exp => {
      out.push(args[0][0].exp())
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][1] * out[m - 1]
        for j = 2; j <= m; j = j + 1 {
          acc = acc +
            @spec.Tensor::scalar(binom(m - 1, j - 1)) * args[0][j] * out[m - j]
        }
        out.push(acc)
      }
    }
    Log => {
      out.push(args[0][0].log())
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j < m; j = j + 1 {
          acc = acc -
            @spec.Tensor::scalar(binom(m - 1, j - 1)) * args[0][j] * out[m - j]
        }
        out.push(acc / args[0][0])
      }
    }
    Sin | Cos => {
      let s : Array[@spec.Tensor] = [args[0][0].sin()]
      let c : Array[@spec.Tensor] = [args[0][0].cos()]
      for m = 1; m <= k; m = m + 1 {
        let mut ds = args[0][1] * c[m - 1]
        let mut dc = -(args[0][1] * s[m - 1])
        for j = 2; j <= m; j = j + 1 {
          let coef = @spec.Tensor::scalar(binom(m - 1, j - 1))
          ds = ds + coef * args[0][j] * c[m - j]
          dc = dc - coef * args[0][j] * s[m - j]
        }
        s.push(ds)
        c.push(dc)
      }
      return match op {
        Sin => s
        _ => c
      }
    }
    Tanh => {
      let y0 = args[0][0].tanh()
      let s : Array[@spec.Tensor] = [y0]
      let one = @spec.Tensor::scalar(1.0)
      let sech2 : Array[@spec.Tensor] = [one - y0 * y0]
      for m = 1; m <= k; m = m + 1 {
        let mut dy = args[0][1] * sech2[m - 1]
        for j = 2; j <= m; j = j + 1 {
          dy = dy +
            @spec.Tensor::scalar(binom(m - 1, j - 1)) *
            args[0][j] *
            sech2[m - j]
        }
        s.push(dy)
        let mut sq = s[0] * s[m]
        for j = 1; j <= m; j = j + 1 {
          sq = sq + @spec.Tensor::scalar(binom(m, j)) * s[j] * s[m - j]
        }
        sech2.push(-sq)
      }
      return s
    }
    Sqrt => {
      let y0 = args[0][0].sqrt()
      out.push(y0)
      let two_y0 = @spec.Tensor::scalar(2.0) * y0
      for m = 1; m <= k; m = m + 1 {
        let mut acc = args[0][m]
        for j = 1; j < m; j = j + 1 {
          acc = acc - @spec.Tensor::scalar(binom(m, j)) * out[j] * out[m - j]
        }
        out.push(acc / two_y0)
      }
    }
    Pow(p) => {
      let a0 = args[0][0]
      out.push(a0.pow_scalar(p))
      for m = 1; m <= k; m = m + 1 {
        let mut lhs = @spec.Tensor::scalar(p) * args[0][1] * out[m - 1]
        for j = 2; j <= m; j = j + 1 {
          lhs = lhs +
            @spec.Tensor::scalar(p * binom(m - 1, j - 1)) *
            args[0][j] *
            out[m - j]
        }
        for j = 1; j < m; j = j + 1 {
          lhs = lhs -
            @spec.Tensor::scalar(binom(m - 1, j)) * args[0][j] * out[m - j]
        }
        out.push(lhs / a0)
      }
    }
    Sum(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].sum(axis?=ax))
      }
    Mean(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].mean(axis?=ax))
      }
    Reshape(sh) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].reshape(sh))
      }
    Transpose(ax) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].transpose(axes=ax))
      }
    Broadcast(sh) =>
      for m = 0; m <= k; m = m + 1 {
        out.push(args[0][m].broadcast_to(sh))
      }
    _ => raise @spec.UnsupportedPrimitive("jet unsupported primitive")
  }
  out
}

///|
impl @spec.TraceHandler for JetTrace with fn apply_prim(self, op, args) {
  let jargs : Array[Array[@spec.Tensor]] = []
  for a in args {
    jargs.push(self.unbox(a))
  }
  self.box_jet(jet_prim(op, jargs, self.order))
}

///|
/// Higher-order truncated Taylor series forward differentiation (`jax.experimental.jet`).
/// Propagates `[primal, d1, d2, ..., dk]` in `O(k^2)` ops instead of `O(2^k)` nested `jvp`.
/// Returns `(primal_out, [d1_out, d2_out, ..., dk_out])`.
pub fn jet(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  primal : @spec.Tensor,
  series : Array[@spec.Tensor],
) -> (@spec.Tensor, Array[@spec.Tensor]) raise @spec.Refused {
  let order = series.length()
  let lv = @spec.current_level() + 1
  let tr : JetTrace = { lv, order, next_id: 0, jets: Map([]), }
  @spec.push_handler(tr)
  defer @spec.pop_handler()
  let coeffs : Array[@spec.Tensor] = [primal]
  for s in series {
    coeffs.push(s)
  }
  let res = tr.unbox(f(tr.box_jet(coeffs)))
  (res[0], res[1:].to_owned())
}
