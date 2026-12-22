// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn stable_softplus_f64(x : Double) -> Double {
  if x > 20.0 {
    x
  } else if x < -20.0 {
    @math.exp(x)
  } else {
    @math.ln(1.0 + @math.exp(x))
  }
}

///|
fn stable_logsumexp_pair_f64(a : Double, b : Double) -> Double {
  let m = if a > b { a } else { b }
  if m.is_inf() {
    return m
  }
  m + @math.ln(@math.exp(a - m) + @math.exp(b - m))
}

///|
fn stable_log1p_f64(x : Double) -> Double {
  if x.abs() < 1.0e-5 {
    x - 0.5 * x * x + x * x * x / 3.0 - x * x * x * x / 4.0
  } else {
    @math.ln(1.0 + x)
  }
}

///|
fn stable_expm1_f64(x : Double) -> Double {
  if x.abs() < 1.0e-5 {
    x + 0.5 * x * x + x * x * x / 6.0 + x * x * x * x / 24.0
  } else {
    @math.exp(x) - 1.0
  }
}

///|
/// Abramowitz-Stegun 7.1.26 error function approximation (|err| < 1.5e-7).
fn erf_f64(x : Double) -> Double {
  let sign = if x < 0.0 { -1.0 } else { 1.0 }
  let ax = x.abs()
  let t = 1.0 / (1.0 + 0.3275911 * ax)
  let poly = (
      (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
      t +
      0.254829592
    ) *
    t
  sign * (1.0 - poly * @math.exp(-(ax * ax)))
}

///|
/// Lanczos approximation for log-Gamma `ln(Gamma(x))` on `x > 0`.
fn lgamma_f64(x : Double) -> Double {
  let g = 7.0
  let coef = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ]
  if x < 0.5 {
    return @math.ln(
      @math.PI / (@math.sin(@math.PI * x) * @math.exp(lgamma_f64(1.0 - x))),
    )
  }
  let z = x - 1.0
  let mut sum = coef[0]
  for i = 1; i < coef.length(); i = i + 1 {
    sum = sum + coef[i] / (z + i.to_double())
  }
  let t = z + g + 0.5
  0.5 * @math.ln(2.0 * @math.PI) + (z + 0.5) * @math.ln(t) - t + @math.ln(sum)
}

///|
/// Digamma function `psi(x) = d/dx ln(Gamma(x))` via asymptotic expansion.
fn digamma_f64(x : Double) -> Double {
  let mut z = x
  let mut acc = 0.0
  if z <= 0.0 {
    return 0.0
  }
  while z < 8.0 {
    acc = acc - 1.0 / z
    z = z + 1.0
  }
  let inv = 1.0 / z
  let inv2 = inv * inv
  acc +
  @math.ln(z) -
  0.5 * inv -
  inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
}

///|
fn map_unary_vjp(
  x : Tensor,
  fwd_fn : (Double) -> Double,
  deriv_fn : (Double) -> Double,
) -> Tensor raise Refused {
  match x {
    Symbolic(a) => return Symbolic(a)
    _ => ()
  }
  custom_vjp(
    ins => {
      let xs = nd_to_doubles(ins[0].to_ndarray())
      let ys = xs.map(fwd_fn)
      let y = Tensor::from_array(ys, shape=ins[0].shape(), dtype=ins[0].dtype())
      (y, [ins[0]])
    },
    (res, g) => {
      let xs = nd_to_doubles(res[0].to_ndarray())
      let gs = nd_to_doubles(g.to_ndarray())
      let ds = Array::makei(xs.length(), i => gs[i] * deriv_fn(xs[i]))
      [Tensor::from_array(ds, shape=res[0].shape(), dtype=res[0].dtype())]
    },
    [x],
  )
}

///|
/// Numerically stable `log(1 + exp(x))` primitive.
pub fn softplus(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Softplus, [x])
}

///|
/// Numerically stable `log(1 + x)` primitive.
pub fn log1p(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Log1p, [x])
}

///|
/// Numerically stable `exp(x) - 1` primitive.
pub fn expm1(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Expm1, [x])
}

///|
/// Elementwise reciprocal square root `1 / sqrt(x)`.
pub fn rsqrt(x : Tensor) -> Tensor raise Refused {
  Tensor::scalar(1.0) / x.sqrt()
}

///|
/// Elementwise tangent `sin(x) / cos(x)`.
pub fn tan(x : Tensor) -> Tensor raise Refused {
  x.sin() / x.cos()
}

///|
/// Differentiable two-argument arctangent `atan2(y, x)`.
pub fn atan2(y : Tensor, x : Tensor) -> Tensor raise Refused {
  match (y, x) {
    (Symbolic(a), Symbolic(b)) => return Symbolic(a.broadcast_with(b))
    (Symbolic(a), _) => return Symbolic(a.broadcast_with(x.aval()))
    (_, Symbolic(b)) => return Symbolic(y.aval().broadcast_with(b))
    _ => ()
  }
  custom_vjp(
    ins => {
      let ys = nd_to_doubles(ins[0].to_ndarray())
      let xs = nd_to_doubles(ins[1].to_ndarray())
      let out = Array::makei(ys.length(), i => @math.atan2(ys[i], xs[i]))
      (
        Tensor::from_array(out, shape=ins[0].shape(), dtype=ins[0].dtype()),
        [ins[0], ins[1]],
      )
    },
    (res, g) => {
      let ys = nd_to_doubles(res[0].to_ndarray())
      let xs = nd_to_doubles(res[1].to_ndarray())
      let gs = nd_to_doubles(g.to_ndarray())
      let gy = Array::makei(ys.length(), i => {
        let den = xs[i] * xs[i] + ys[i] * ys[i]
        if den == 0.0 {
          0.0
        } else {
          gs[i] * xs[i] / den
        }
      })
      let gx = Array::makei(ys.length(), i => {
        let den = xs[i] * xs[i] + ys[i] * ys[i]
        if den == 0.0 {
          0.0
        } else {
          -gs[i] * ys[i] / den
        }
      })
      [
        Tensor::from_array(gy, shape=res[0].shape(), dtype=res[0].dtype()),
        Tensor::from_array(gx, shape=res[1].shape(), dtype=res[1].dtype()),
      ]
    },
    [y, x],
  )
}

///|
/// Differentiable hyperbolic sine `sinh(x)`.
pub fn sinh(x : Tensor) -> Tensor raise Refused {
  let half = Tensor::scalar(0.5)
  (x.exp() - (-x).exp()) * half
}

///|
/// Differentiable hyperbolic cosine `cosh(x)`.
pub fn cosh(x : Tensor) -> Tensor raise Refused {
  let half = Tensor::scalar(0.5)
  (x.exp() + (-x).exp()) * half
}

///|
/// Differentiable inverse hyperbolic sine `asinh(x)`.
pub fn asinh(x : Tensor) -> Tensor raise Refused {
  map_unary_vjp(x, v => @math.ln(v + (v * v + 1.0).sqrt()), v => {
    1.0 / (v * v + 1.0).sqrt()
  })
}

///|
/// Differentiable inverse hyperbolic cosine `acosh(x)` (`x >= 1`).
pub fn acosh(x : Tensor) -> Tensor raise Refused {
  map_unary_vjp(x, v => @math.ln(v + (v * v - 1.0).sqrt()), v => {
    1.0 / (v * v - 1.0).sqrt()
  })
}

///|
/// Differentiable inverse hyperbolic tangent `atanh(x)` (`|x| < 1`).
pub fn atanh(x : Tensor) -> Tensor raise Refused {
  map_unary_vjp(x, v => 0.5 * @math.ln((1.0 + v) / (1.0 - v)), v => {
    1.0 / (1.0 - v * v)
  })
}

///|
/// Differentiable Gauss error function `erf(x)`.
pub fn erf(x : Tensor) -> Tensor raise Refused {
  let scale = 2.0 / @math.PI.sqrt()
  map_unary_vjp(x, erf_f64, v => scale * @math.exp(-(v * v)))
}

///|
/// Differentiable complementary error function `erfc(x) = 1 - erf(x)`.
pub fn erfc(x : Tensor) -> Tensor raise Refused {
  Tensor::scalar(1.0) - erf(x)
}

///|
/// Differentiable log-Gamma function `lgamma(x)`.
pub fn lgamma(x : Tensor) -> Tensor raise Refused {
  map_unary_vjp(x, lgamma_f64, digamma_f64)
}

///|
/// Digamma function `psi(x) = d/dx lgamma(x)` with finite-difference trigamma VJP.
pub fn digamma(x : Tensor) -> Tensor raise Refused {
  map_unary_vjp(x, digamma_f64, v => {
    let h = 1.0e-5
    (digamma_f64(v + h) - digamma_f64(v - h)) / (2.0 * h)
  })
}

///|
/// Elementwise sign returning `-1.0`, `0.0`, or `1.0` (zero gradient).
pub fn sign(x : Tensor) -> Tensor raise Refused {
  match x {
    Symbolic(a) => return Symbolic(a)
    _ => ()
  }
  custom_vjp(
    ins => {
      let xs = nd_to_doubles(ins[0].to_ndarray())
      let ys = xs.map(v => {
        if v > 0.0 {
          1.0
        } else if v < 0.0 {
          -1.0
        } else {
          0.0
        }
      })
      (Tensor::from_array(ys, shape=ins[0].shape(), dtype=ins[0].dtype()), [])
    },
    (_res, _g) => [Tensor::zeros(x.shape(), dtype=x.dtype())],
    [x],
  )
}

///|
/// Elementwise clamp to `[lo, hi]` with straight-through interior gradient.
pub fn clamp(x : Tensor, lo~ : Double, hi~ : Double) -> Tensor raise Refused {
  match x {
    Symbolic(a) => return Symbolic(a)
    _ => ()
  }
  custom_vjp(
    ins => {
      let xs = nd_to_doubles(ins[0].to_ndarray())
      let ys = xs.map(v => if v < lo { lo } else if v > hi { hi } else { v })
      (
        Tensor::from_array(ys, shape=ins[0].shape(), dtype=ins[0].dtype()),
        [ins[0]],
      )
    },
    (res, g) => {
      let xs = nd_to_doubles(res[0].to_ndarray())
      let gs = nd_to_doubles(g.to_ndarray())
      let ds = Array::makei(xs.length(), i => {
        if xs[i] >= lo && xs[i] <= hi {
          gs[i]
        } else {
          0.0
        }
      })
      [Tensor::from_array(ds, shape=res[0].shape(), dtype=res[0].dtype())]
    },
    [x],
  )
}

///|
/// Replaces `NaN`, `+Inf`, and `-Inf` elements with finite values.
pub fn nan_to_num(
  x : Tensor,
  nan~ : Double = 0.0,
  posinf~ : Double = 1.0e30,
  neginf~ : Double = -1.0e30,
) -> Tensor raise Refused {
  match x {
    Symbolic(a) => return Symbolic(a)
    _ => ()
  }
  custom_vjp(
    ins => {
      let xs = nd_to_doubles(ins[0].to_ndarray())
      let ys = xs.map(v => {
        if v.is_nan() {
          nan
        } else if v.is_pos_inf() {
          posinf
        } else if v.is_neg_inf() {
          neginf
        } else {
          v
        }
      })
      (
        Tensor::from_array(ys, shape=ins[0].shape(), dtype=ins[0].dtype()),
        [ins[0]],
      )
    },
    (res, g) => {
      let xs = nd_to_doubles(res[0].to_ndarray())
      let gs = nd_to_doubles(g.to_ndarray())
      let ds = Array::makei(xs.length(), i => {
        if xs[i].is_nan() || xs[i].is_inf() {
          0.0
        } else {
          gs[i]
        }
      })
      [Tensor::from_array(ds, shape=res[0].shape(), dtype=res[0].dtype())]
    },
    [x],
  )
}

///|
/// Sigmoid Linear Unit activation `x * sigmoid(x)`.
pub fn silu(x : Tensor) -> Tensor raise Refused {
  x * x.sigmoid()
}

///|
/// Gaussian Error Linear Unit activation `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu(x : Tensor) -> Tensor raise Refused {
  let inv_s2 = Tensor::scalar(1.0 / 2.0.sqrt())
  Tensor::scalar(0.5) * x * (Tensor::scalar(1.0) + erf(x * inv_s2))
}
