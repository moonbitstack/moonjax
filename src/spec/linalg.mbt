// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_rfft_nd(nd : @moonvec.NDArray) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  if sh.length() != 1 {
    raise RankMismatch("rfft expects 1D real tensor")
  }
  let cs = @fft.rfft(nd_to_doubles(nd))
  let out : Array[Double] = Array(capacity=cs.length() * 2)
  for c in cs {
    out.push(c.re)
    out.push(c.im)
  }
  @moonvec.from_doubles(out, [cs.length(), 2], dtype=@moonvec.F64) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
fn eval_irfft_nd(
  nd : @moonvec.NDArray,
  n : Int32,
) -> @moonvec.NDArray raise Refused {
  let sh = nd.shape()
  if sh.length() != 2 || sh[1] != 2 {
    raise RankMismatch("irfft expects [K, 2] (re, im) tensor")
  }
  let d = nd_to_doubles(nd)
  let cs : Array[@moonnum.Complex] = Array::makei(sh[0], i => @moonnum.Complex::{
    re: d[i * 2],
    im: d[i * 2 + 1],
  })
  let out = @fft.irfft(cs, n~)
  @moonvec.from_doubles(out, [out.length()], dtype=@moonvec.F64) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Einstein summation contraction.
pub fn einsum(spec : String, tensors : Array[Tensor]) -> Tensor raise Refused {
  dispatch_prim(Einsum(spec~), tensors)
}

///|
/// Cholesky lower-triangular factor `L` such that `A = L L^T`.
pub fn cholesky(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Cholesky, [x])
}

///|
/// Differentiable triangular linear system solver.
pub fn solve_triangular(
  a : Tensor,
  b : Tensor,
  lower~ : Bool = true,
  trans~ : Bool = false,
) -> Tensor raise Refused {
  dispatch_prim(SolveTriangular(lower~, trans~), [a, b])
}

///|
/// Differentiable singular values of matrix `x`.
pub fn svd_values(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(SvdValues, [x])
}

///|
/// Differentiable 1D real-to-complex FFT returning `[N/2 + 1, 2]`.
pub fn rfft(x : Tensor) -> Tensor raise Refused {
  dispatch_prim(Rfft, [x])
}

///|
/// Differentiable 1D complex-to-real inverse FFT of length `n`.
pub fn irfft(x : Tensor, n~ : Int32) -> Tensor raise Refused {
  dispatch_prim(Irfft(n~), [x])
}

///|
/// Implicit-adjoint differentiable linear solve `A x = b` via `@moonvec/linalg.solve`.
pub fn solve(a : Tensor, b : Tensor) -> Tensor raise Refused {
  let b_is_1d = b.ndim() == 1
  custom_vjp(
    ins => {
      let an = ins[0].to_ndarray()
      let bn = ins[1].to_ndarray()
      let x = @linalg.solve(an, bn) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let xt = Eager(x)
      (xt, [ins[0], xt])
    },
    (res, g) => {
      let an = res[0].to_ndarray()
      let xn = res[1].to_ndarray()
      let gn = g.to_ndarray()
      let at = @moonvec.transpose(an, axes=[1, 0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let db = @linalg.solve(at, gn) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let db2 = if b_is_1d {
        @moonvec.reshape(db, [db.shape()[0], 1]) catch {
          err => raise ShapeMismatch("\{err}")
        }
      } else {
        db
      }
      let x2 = if b_is_1d {
        @moonvec.reshape(xn, [xn.shape()[0], 1]) catch {
          err => raise ShapeMismatch("\{err}")
        }
      } else {
        xn
      }
      let x2t = @moonvec.transpose(x2, axes=[1, 0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let da_pos = @moonvec.matmul(db2, x2t) catch {
        err => raise ShapeMismatch("\{err}")
      }
      [Eager(-da_pos), Eager(db)]
    },
    [a, b],
  )
}

///|
/// Full QR factorization `(Q, R)` backed by `@moonvec/linalg.qr`.
pub fn qr(a : Tensor) -> (Tensor, Tensor) raise Refused {
  let (q, r) = @linalg.qr(a.to_ndarray()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  (Eager(q), Eager(r))
}

///|
/// Full SVD factorization `(U, S, Vt)` backed by `@moonvec/linalg.svd`.
pub fn svd(a : Tensor) -> (Tensor, Tensor, Tensor) raise Refused {
  let (u, s, vt) = @linalg.svd(a.to_ndarray()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  (Eager(u), Eager(s), Eager(vt))
}

///|
/// Symmetric/Hermitian eigendecomposition `(values, vectors)` backed by `@moonvec/linalg.eigh`.
pub fn eigh(a : Tensor) -> (Tensor, Tensor) raise Refused {
  let (vals, vecs) = @linalg.eigh(a.to_ndarray()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  (Eager(vals), Eager(vecs))
}

///|
/// Differentiable `(sign, log(|det(A)|))` with inverse-transpose VJP `g * A^{-T}`.
pub fn slogdet(a : Tensor) -> (Double, Tensor) raise Refused {
  let det_val = @linalg.det(a.to_ndarray()) catch {
    err => raise ShapeMismatch("\{err}")
  }
  let sgn = if det_val > 0.0 { 1.0 } else if det_val < 0.0 { -1.0 } else { 0.0 }
  let logabs = custom_vjp(
    ins => {
      let d = @linalg.det(ins[0].to_ndarray()) catch {
        err => raise ShapeMismatch("\{err}")
      }
      (Tensor::scalar(@math.ln(d.abs())), [ins[0]])
    },
    (res, g) => {
      let inv_a = @linalg.inv(res[0].to_ndarray()) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let inv_t = @moonvec.transpose(inv_a, axes=[1, 0]) catch {
        err => raise ShapeMismatch("\{err}")
      }
      let gv = g.item()
      [Eager(inv_t) * Tensor::scalar(gv)]
    },
    [a],
  )
  (sgn, logabs)
}

///|
/// 2D real-to-complex FFT returning `[H, W/2 + 1, 2]`.
pub fn rfft2(x : Tensor) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    raise RankMismatch("rfft2 expects 2D real tensor")
  }
  let h = sh[0]
  let w = sh[1]
  let xd = nd_to_doubles(x.to_ndarray())
  let rows = Array::makei(h, r => Array::makei(w, c => xd[r * w + c]))
  let spec = @fft.rfft2(rows)
  let cols = spec[0].length()
  let out : Array[Double] = Array(capacity=h * cols * 2)
  for r = 0; r < h; r = r + 1 {
    for c = 0; c < cols; c = c + 1 {
      out.push(spec[r][c].re)
      out.push(spec[r][c].im)
    }
  }
  Tensor::from_array(out, shape=[h, cols, 2], dtype=F64)
}

///|
/// 2D complex-to-real inverse FFT recovering `[H, cols]`.
pub fn irfft2(x : Tensor, cols~ : Int32) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 3 || sh[2] != 2 {
    raise RankMismatch("irfft2 expects [H, W_spec, 2] tensor")
  }
  let h = sh[0]
  let ws = sh[1]
  let xd = nd_to_doubles(x.to_ndarray())
  let rows = Array::makei(h, r => {
    Array::makei(ws, c => {
      let idx = (r * ws + c) * 2
      @moonnum.Complex::{ re: xd[idx], im: xd[idx + 1], }
    })
  })
  let img = @fft.irfft2(rows, cols~)
  let out : Array[Double] = Array(capacity=h * cols)
  for r = 0; r < h; r = r + 1 {
    for c = 0; c < cols; c = c + 1 {
      out.push(img[r][c])
    }
  }
  Tensor::from_array(out, shape=[h, cols], dtype=F64)
}

///|
/// Complex-valued tensor represented as trailing `[..., 2]` `(re, im)` pairs.
/// Complex conjugate `conj(a + bi) = a - bi` (exact Wirtinger adjoint).
pub fn conj(z : Tensor) -> Tensor raise Refused {
  let sh = z.shape()
  if sh.is_empty() || sh[sh.length() - 1] != 2 {
    raise ShapeMismatch("conj expects trailing dimension 2 (re, im)")
  }
  let scale = Tensor::from_array([1.0, -1.0], shape=[2], dtype=z.dtype())
  z * scale
}

///|
/// Extracts real part from trailing `[..., 2]` complex representation.
pub fn real(z : Tensor) -> Tensor raise Refused {
  let ax = z.ndim() - 1
  squeeze(z.slice_axis(start=0, end=1, axis=ax), axis=ax)
}

///|
/// Extracts imaginary part from trailing `[..., 2]` complex representation.
pub fn imag(z : Tensor) -> Tensor raise Refused {
  let ax = z.ndim() - 1
  squeeze(z.slice_axis(start=1, end=2, axis=ax), axis=ax)
}

///|
/// Differentiable complex modulus `sqrt(re^2 + im^2 + eps)`.
pub fn cabs(z : Tensor, eps~ : Double = 1.0e-12) -> Tensor raise Refused {
  let r = real(z)
  let im = imag(z)
  (r * r + im * im + Tensor::scalar(eps)).sqrt()
}

///|
/// Constructs trailing `[..., 2]` complex tensor from magnitude `mag` and phase `angle`.
pub fn polar(mag : Tensor, angle : Tensor) -> Tensor raise Refused {
  let re = mag * angle.cos()
  let im = mag * angle.sin()
  stack([re, im], axis=-1)
}
