///|
test "jit recompiles per signature and caches repeats" {
  let compiled = @jit.jit(
    fn(args) {
      let x = args[0]
      [x * x]
    },
    donate_argnums=[0],
  )
  let a = @spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  let r1 = compiled.call([a])[0].to_doubles()
  assert_true((r1[2] - 9.0).abs() < 1.0e-5)
  assert_eq(compiled.compile_count(), 1)
  let b = @spec.Tensor::from_array([2.0, 4.0], shape=[2])
  let r2 = compiled.call([b])[0].to_doubles()
  assert_true((r2[1] - 16.0).abs() < 1.0e-5)
  assert_eq(compiled.compile_count(), 2)
  let _ = compiled.call([b])
  assert_eq(compiled.compile_count(), 2)
  assert_true(compiled.used_ggml())
}

///|
test "single cpu mesh and pmap map across shards" {
  let mesh = @jit.DeviceMesh::single_cpu()
  assert_eq(mesh.size(), 1)
  let x = @spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  let out = @jit.pmap(z => z * @spec.Tensor::scalar(2.0), x, mesh~).to_doubles()
  assert_true((out[0] - 2.0).abs() < 1.0e-5)
  assert_true((out[1] - 4.0).abs() < 1.0e-5)
  assert_true((out[2] - 6.0).abs() < 1.0e-5)
}
