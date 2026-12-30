// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Alias for `select(cond, on_true, on_false)`.
pub fn where_(
  cond : Tensor,
  on_true : Tensor,
  on_false : Tensor,
) -> Tensor raise Refused {
  select(cond, on_true, on_false)
}

///|
/// Fills elements where `mask` is non-zero with scalar `value`.
pub fn masked_fill(
  x : Tensor,
  mask : Tensor,
  value : Double,
) -> Tensor raise Refused {
  select(mask, Tensor::scalar(value), x)
}

///|
/// Gathers along a 1D index array (alias for `gather`).
pub fn take_along(
  x : Tensor,
  indices : Array[Int32],
  axis~ : Int32 = 0,
) -> Tensor raise Refused {
  gather(x, indices, axis~)
}

///|
/// Lower-triangular mask of a 2D matrix with diagonal offset `k`.
pub fn tril(x : Tensor, k~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    raise RankMismatch("tril expects 2D tensor")
  }
  let mask = Array::make(sh[0] * sh[1], 0.0)
  for r = 0; r < sh[0]; r = r + 1 {
    for c = 0; c < sh[1]; c = c + 1 {
      if c <= r + k {
        mask[r * sh[1] + c] = 1.0
      }
    }
  }
  x * Tensor::from_array(mask, shape=sh, dtype=x.dtype())
}

///|
/// Upper-triangular mask of a 2D matrix with diagonal offset `k`.
pub fn triu(x : Tensor, k~ : Int32 = 0) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    raise RankMismatch("triu expects 2D tensor")
  }
  let mask = Array::make(sh[0] * sh[1], 0.0)
  for r = 0; r < sh[0]; r = r + 1 {
    for c = 0; c < sh[1]; c = c + 1 {
      if c >= r + k {
        mask[r * sh[1] + c] = 1.0
      }
    }
  }
  x * Tensor::from_array(mask, shape=sh, dtype=x.dtype())
}

///|
/// Creates a diagonal 2D matrix from a 1D vector, or extracts diagonal of a 2D matrix.
pub fn diag(x : Tensor) -> Tensor raise Refused {
  let sh = x.shape()
  if sh.length() == 1 {
    let n = sh[0]
    let eye = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      eye[i * n + i] = 1.0
    }
    x.reshape([n, 1]).broadcast_to([n, n]) *
    Tensor::from_array(eye, shape=[n, n], dtype=x.dtype())
  } else if sh.length() == 2 {
    let n = if sh[0] < sh[1] { sh[0] } else { sh[1] }
    let eye = Array::make(sh[0] * sh[1], 0.0)
    for i = 0; i < n; i = i + 1 {
      eye[i * sh[1] + i] = 1.0
    }
    (x * Tensor::from_array(eye, shape=sh, dtype=x.dtype()))
    .sum(axis=1)
    .slice_axis(start=0, end=n, axis=0)
  } else {
    raise RankMismatch("diag expects 1D or 2D tensor")
  }
}

///|
/// Returns 2D coordinate grids `(xx, yy)` from 1D tensors `xs` and `ys`.
pub fn meshgrid(xs : Tensor, ys : Tensor) -> (Tensor, Tensor) raise Refused {
  let nx = xs.size()
  let ny = ys.size()
  let xx = xs.reshape([1, nx]).broadcast_to([ny, nx])
  let yy = ys.reshape([ny, 1]).broadcast_to([ny, nx])
  (xx, yy)
}

///|
/// Pairwise Euclidean distance matrix `[M, N]` between point clouds `a: [M, D]` and `b: [N, D]`.
pub fn cdist(a : Tensor, b : Tensor) -> Tensor raise Refused {
  let ash = a.shape()
  let bsh = b.shape()
  if ash.length() != 2 || bsh.length() != 2 || ash[1] != bsh[1] {
    raise ShapeMismatch("cdist expects [M, D] and [N, D] tensors")
  }
  let m = ash[0]
  let n = bsh[0]
  let aa = (a * a).sum(axis=1).reshape([m, 1])
  let bb = (b * b).sum(axis=1).reshape([1, n])
  let sq = aa + bb - Tensor::scalar(2.0) * a.matmul(b.transpose())
  (sq.relu() + Tensor::scalar(1.0e-12)).sqrt()
}
