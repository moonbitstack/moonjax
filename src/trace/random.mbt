// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Pure functional PRNG key backed by `moonrand` ChaCha12.
pub struct PrngKey {
  seed : UInt64
}

///|
/// Creates a root `PrngKey` from a 64-bit seed.
pub fn PrngKey::new(seed : UInt64) -> PrngKey {
  { seed, }
}

///|
/// Deterministically splits one `PrngKey` into `count` independent child keys.
pub fn PrngKey::split(self : PrngKey, count~ : Int32 = 2) -> Array[PrngKey] {
  let out : Array[PrngKey] = []
  let mut s = self.seed
  for _i = 0; _i < count; _i = _i + 1 {
    s = s * 6364136223846793005UL + 1442695040888963407UL
    out.push({ seed: s, })
  }
  out
}

///|
/// Deterministically folds an arbitrary integer salt into this key.
pub fn PrngKey::fold_in(self : PrngKey, data : UInt64) -> PrngKey {
  { seed: self.seed ^ (data * 0x9E3779B97F4A7C15UL), }
}

///|
fn key_bytes(seed : UInt64) -> Bytes {
  let b = FixedArray::make(32, b'\x00')
  for i = 0; i < 8; i = i + 1 {
    b[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  Bytes::from_array(b)
}

///|
/// Samples uniform floating-point values in `[minval, maxval)`.
pub fn PrngKey::uniform(
  self : PrngKey,
  shape : Array[Int32],
  minval~ : Double = 0.0,
  maxval~ : Double = 1.0,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.uniform(rng, minval, maxval))
  }
  @spec.Tensor::from_array(vals, shape~)
}

///|
/// Samples Gaussian values `N(mean, std^2)`.
pub fn PrngKey::normal(
  self : PrngKey,
  shape : Array[Int32],
  mean~ : Double = 0.0,
  std~ : Double = 1.0,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=mean, sigma=std))
  }
  @spec.Tensor::from_array(vals, shape~)
}

///|
/// Samples `{0.0, 1.0}` Bernoulli indicator tensor with success probability `p`.
pub fn PrngKey::bernoulli(
  self : PrngKey,
  shape : Array[Int32],
  p~ : Double = 0.5,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals = Array::makei(n, fn(_i) {
    if @moonrand.uniform(rng, 0.0, 1.0) < p {
      1.0
    } else {
      0.0
    }
  })
  @spec.Tensor::from_array(vals, shape~)
}

///|
/// Samples discrete category indices from unnormalized log-probabilities `logits`.
pub fn PrngKey::categorical(
  self : PrngKey,
  logits : @spec.Tensor,
) -> Int32 raise @spec.Refused {
  let ls = logits.to_doubles()
  if ls.is_empty() {
    raise @spec.InvalidArgument("categorical requires non-empty logits")
  }
  let mut m = ls[0]
  for v in ls {
    if v > m {
      m = v
    }
  }
  let exps = ls.map(fn(v) { @math.exp(v - m) })
  let mut total = 0.0
  for e in exps {
    total = total + e
  }
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let u = @moonrand.uniform(rng, 0.0, total)
  let mut acc = 0.0
  for i = 0; i < exps.length(); i = i + 1 {
    acc = acc + exps[i]
    if u <= acc {
      return i
    }
  }
  exps.length() - 1
}

///|
/// Samples standard truncated normal values clipped inside `[lower, upper]`.
pub fn PrngKey::trunc_normal(
  self : PrngKey,
  shape : Array[Int32],
  lower~ : Double = -2.0,
  upper~ : Double = 2.0,
) -> @spec.Tensor raise @spec.Refused {
  let rng = @moonrand.seeded(key_bytes(self.seed)[:])
  let n = @spec.ShapedArray::new(shape).size()
  let vals : Array[Double] = []
  for _i = 0; _i < n; _i = _i + 1 {
    let mut v = @moonrand.gauss(rng, mu=0.0, sigma=1.0)
    let mut tries = 0
    while (v < lower || v > upper) && tries < 64 {
      v = @moonrand.gauss(rng, mu=0.0, sigma=1.0)
      tries = tries + 1
    }
    if v < lower {
      v = lower
    }
    if v > upper {
      v = upper
    }
    vals.push(v)
  }
  @spec.Tensor::from_array(vals, shape~)
}

///|
/// Samples a random Haar-orthogonal `[n, n]` matrix via QR factorization.
pub fn PrngKey::orthogonal(
  self : PrngKey,
  n : Int32,
) -> @spec.Tensor raise @spec.Refused {
  let g = self.normal([n, n])
  let (q, _) = @linalg.qr(g.to_ndarray()) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  @spec.Eager(q)
}

///|
/// Runtime numeric safety checks supported by `checkify`.
#derive(Eq, @debug.Debug)
pub(all) enum CheckKind {
  NaN
  DivZero
  Oob
}

///|
/// Functional runtime check error captured by `checkify`.
#derive(Eq, @debug.Debug)
pub(all) struct CheckError {
  kind : CheckKind
  message : String
}

///|
/// Functional runtime check wrapper (`jax.experimental.checkify`).
/// Returns `(result_opt, error_opt)` capturing `NaN`, division-by-zero, or out-of-bounds errors.
pub fn checkify(
  checks~ : Array[CheckKind] = [NaN, DivZero],
  body : () -> @spec.Tensor raise @spec.Refused,
) -> (@spec.Tensor?, CheckError?) {
  let res = body() catch {
    err => return (None, Some({ kind: Oob, message: "\{err}", }))
  }
  let want_nan = checks.contains(NaN)
  let want_div = checks.contains(DivZero)
  match res {
    Eager(nd) => {
      let ds = nd.to_doubles() catch {
        err => return (None, Some({ kind: Oob, message: "\{err}", }))
      }
      for i = 0; i < ds.length(); i = i + 1 {
        if want_nan && ds[i].is_nan() {
          return (
            Some(res),
            Some({ kind: NaN, message: "NaN detected at element \{i}", }),
          )
        }
        if want_div && ds[i].is_inf() {
          return (
            Some(res),
            Some({
              kind: DivZero,
              message: "Inf / DivZero detected at element \{i}",
            }),
          )
        }
      }
      (Some(res), None)
    }
    _ => (Some(res), None)
  }
}
