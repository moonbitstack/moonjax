///|
test "pytree flatten and unflatten round trip" {
  let pair = (@spec.Tensor::scalar(2.0), @spec.Tensor::scalar(5.0))
  let (leaves, def) = @spec.tree_flatten(pair)
  assert_eq(leaves.length(), 2)
  let restored : (@spec.Tensor, @spec.Tensor) = @spec.tree_unflatten(
    def,
    leaves[:],
  )
  assert_eq(restored.0.item(), 2.0)
  assert_eq(restored.1.item(), 5.0)
  let mapped = @spec.tree_map(v => v * @spec.Tensor::scalar(2.0), pair)
  assert_eq(mapped.0.item(), 4.0)
  assert_eq(mapped.1.item(), 10.0)
}

///|
test "tensor methods cover shape, reductions and linear algebra" {
  let x = @spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  assert_eq(x.shape(), [2, 2])
  assert_eq(x.dtype(), @spec.F64)
  assert_eq(x.transpose().to_doubles(), [1.0, 3.0, 2.0, 4.0])
  assert_eq(x.matmul(x).to_doubles(), [7.0, 10.0, 15.0, 22.0])
  assert_eq(x.sum(axis=0).to_doubles(), [4.0, 6.0])
  assert_eq(x.mean().item(), 2.5)
  assert_eq(x.reshape([4]).shape(), [4])
  assert_eq(@spec.Tensor::zeros([2]).to_doubles(), [0.0, 0.0])
  assert_eq(@spec.Tensor::ones([2]).to_doubles(), [1.0, 1.0])
  let y = @spec.Tensor::from_array([2.0, -1.0], shape=[2])
  assert_eq(y.relu().to_doubles(), [2.0, 0.0])
  assert_true((y.abs().to_doubles()[1] - 1.0).abs() < 1.0e-12)
  assert_true((y.pow_scalar(3.0).to_doubles()[0] - 8.0).abs() < 1.0e-12)
}

///|
test "shaped array broadcasts and reports size" {
  let a = @spec.ShapedArray::new([2, 1])
  let b = @spec.ShapedArray::new([3])
  let out = a.broadcast_with(b)
  assert_eq(out.shape, [2, 3])
  assert_eq(out.ndim(), 2)
  assert_eq(out.size(), 6)
}

///|
test "select chooses elements through a boolean mask" {
  let cond = @spec.Eager(
    @moonvec.greater(
      @spec.Tensor::from_array([1.0, -2.0], shape=[2]).to_ndarray(),
      @moonvec.zeros([2], dtype=@moonvec.F64),
    ) catch {
      _ => abort("greater failed")
    },
  )
  let picked = @spec.select(
    cond,
    @spec.Tensor::from_array([10.0, 20.0], shape=[2]),
    @spec.Tensor::from_array([-1.0, -2.0], shape=[2]),
  )
  assert_eq(picked.to_doubles(), [10.0, -2.0])
}
