// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Zero-copy wrapper around an existing `@moonvec.NDArray`.
pub fn Tensor::from_layout(nd : @moonvec.NDArray) -> Tensor {
  Eager(nd)
}

///|
/// Materializes underlying `@moonvec.NDArray` for `Eager` tensors.
pub fn Tensor::to_ndarray(self : Tensor) -> @moonvec.NDArray raise Refused {
  match self {
    Eager(a) => a
    Symbolic(_) => raise TraceEscape("cannot materialise Symbolic tensor")
    Traced(_) => raise TraceEscape("cannot materialise Traced tensor")
  }
}

///|
/// Materializes row-major `Double` array copy.
pub fn Tensor::to_doubles(self : Tensor) -> Array[Double] raise Refused {
  let arr = self.to_ndarray()
  arr.to_doubles() catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Quantizes a flat `Eager` tensor into an OCP Microscaling `MxBlock` (`MXFP8`/`MXFP6`/`MXFP4`).
pub fn Tensor::to_mx_block(
  self : Tensor,
  format~ : @fp.MxFormat = @fp.MxFp8E4M3,
) -> @fp.MxBlock raise Refused {
  let ds = self.to_doubles()
  let fs = ds.map(v => Float::from_double(v))
  @fp.mx_quantize_f32(fs[:], format~) catch {
    err => raise ShapeMismatch("\{err}")
  }
}

///|
/// Dequantizes an OCP Microscaling `MxBlock` back into a 1D `Eager` `F32` tensor.
pub fn Tensor::from_mx_block(block : @fp.MxBlock) -> Tensor raise Refused {
  let fs = @fp.mx_dequantize_f32(block) catch {
    err => raise ShapeMismatch("\{err}")
  }
  let ds = fs.map(v => v.to_double())
  Tensor::from_array(ds, shape=[ds.length()], dtype=F32)
}

///|
/// Converts a row-major tensor shape to ggml column-major `ne` extents.
pub fn to_ggml_shape(shape : ArrayView[Int32]) -> Array[Int32] {
  if shape.length() == 0 {
    [1]
  } else if shape.length() == 2 {
    [shape[1], shape[0]]
  } else {
    shape.to_owned()
  }
}

///|
/// Structural descriptor of a flattened `Pytree`.
#derive(Eq, @debug.Debug)
pub(all) enum TreeDef {
  Leaf
  Node(kind~ : String, keys~ : Array[String], children~ : Array[TreeDef])
}

///|
/// Open Pytree contract for flattening/unflattening arbitrary nested containers across transforms.
pub(open) trait Pytree {
  fn flatten(Self) -> (Array[Tensor], TreeDef)
  fn unflatten(TreeDef, ArrayView[Tensor]) -> Self raise Refused
}

///|
pub impl Pytree for Tensor with fn flatten(self) {
  ([self], Leaf)
}

///|
pub impl Pytree for Tensor with fn unflatten(def, leaves) {
  match def {
    Leaf =>
      if leaves.length() == 1 {
        leaves[0]
      } else {
        raise InvalidArgument("expected 1 leaf for Tensor")
      }
    _ => raise InvalidArgument("expected Leaf TreeDef for Tensor")
  }
}

///|
pub impl Pytree for Array[Tensor] with fn flatten(self) {
  let children : Array[TreeDef] = []
  for _ in self {
    children.push(Leaf)
  }
  (self.copy(), Node(kind="array", keys=[], children~))
}

///|
pub impl Pytree for Array[Tensor] with fn unflatten(def, leaves) {
  match def {
    Node(kind="array", children~, ..) => {
      if leaves.length() != children.length() {
        raise InvalidArgument("array pytree leaf count mismatch")
      }
      leaves.to_owned()
    }
    _ => raise InvalidArgument("expected array TreeDef")
  }
}

///|
fn count_leaves(def : TreeDef) -> Int32 {
  match def {
    Leaf => 1
    Node(children~, ..) => {
      let mut s = 0
      for c in children {
        s = s + count_leaves(c)
      }
      s
    }
  }
}

///|
pub impl[A : Pytree, B : Pytree] Pytree for (A, B) with fn flatten(self) {
  let (la, da) = A::flatten(self.0)
  let (lb, db) = B::flatten(self.1)
  let out : Array[Tensor] = []
  for x in la {
    out.push(x)
  }
  for x in lb {
    out.push(x)
  }
  (out, Node(kind="tuple2", keys=[], children=[da, db]))
}

///|
pub impl[A : Pytree, B : Pytree] Pytree for (A, B) with fn unflatten(
  def,
  leaves,
) {
  match def {
    Node(kind="tuple2", children~, ..) => {
      if children.length() != 2 {
        raise InvalidArgument("expected 2 children in tuple2")
      }
      let na = count_leaves(children[0])
      let a = A::unflatten(children[0], leaves[:na])
      let b = B::unflatten(children[1], leaves[na:])
      (a, b)
    }
    _ => raise InvalidArgument("expected tuple2 TreeDef")
  }
}

///|
pub impl Pytree for Map[String, Tensor] with fn flatten(self) {
  let keys : Array[String] = []
  for k in self.keys() {
    keys.push(k)
  }
  keys.sort()
  let leaves : Array[Tensor] = []
  let children : Array[TreeDef] = []
  for k in keys {
    leaves.push(self[k])
    children.push(Leaf)
  }
  (leaves, Node(kind="map", keys~, children~))
}

///|
pub impl Pytree for Map[String, Tensor] with fn unflatten(def, leaves) {
  match def {
    Node(kind="map", keys~, children~) => {
      if keys.length() != children.length() || leaves.length() != keys.length() {
        raise InvalidArgument("map pytree leaf count mismatch")
      }
      let out : Map[String, Tensor] = Map([])
      for i = 0; i < keys.length(); i = i + 1 {
        out[keys[i]] = leaves[i]
      }
      out
    }
    _ => raise InvalidArgument("expected map TreeDef")
  }
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn flatten(
  self,
) {
  let (la, da) = A::flatten(self.0)
  let (lb, db) = B::flatten(self.1)
  let (lc, dc) = C::flatten(self.2)
  let out : Array[Tensor] = []
  for x in la {
    out.push(x)
  }
  for x in lb {
    out.push(x)
  }
  for x in lc {
    out.push(x)
  }
  (out, Node(kind="tuple3", keys=[], children=[da, db, dc]))
}

///|
pub impl[A : Pytree, B : Pytree, C : Pytree] Pytree for (A, B, C) with fn unflatten(
  def,
  leaves,
) {
  match def {
    Node(kind="tuple3", children~, ..) => {
      if children.length() != 3 {
        raise InvalidArgument("expected 3 children in tuple3")
      }
      let na = count_leaves(children[0])
      let nb = count_leaves(children[1])
      let a = A::unflatten(children[0], leaves[:na])
      let b = B::unflatten(children[1], leaves[na:na + nb])
      let c = C::unflatten(children[2], leaves[na + nb:])
      (a, b, c)
    }
    _ => raise InvalidArgument("expected tuple3 TreeDef")
  }
}

///|
/// Flattens a `Pytree` into `(leaves, TreeDef)`.
pub fn[T : Pytree] tree_flatten(x : T) -> (Array[Tensor], TreeDef) {
  T::flatten(x)
}

///|
/// Reconstructs a `Pytree` from its `TreeDef` and replacement leaf slice.
pub fn[T : Pytree] tree_unflatten(
  def : TreeDef,
  leaves : ArrayView[Tensor],
) -> T raise Refused {
  T::unflatten(def, leaves)
}

///|
/// Extracts flat leaf array from a `Pytree`.
pub fn[T : Pytree] tree_leaves(x : T) -> Array[Tensor] {
  T::flatten(x).0
}

///|
/// Applies `f` to every tensor leaf preserving container structure.
pub fn[T : Pytree] tree_map(
  f : (Tensor) -> Tensor raise Refused,
  x : T,
) -> T raise Refused {
  let (leaves, def) = T::flatten(x)
  let mapped : Array[Tensor] = []
  for l in leaves {
    mapped.push(f(l))
  }
  T::unflatten(def, mapped[:])
}
