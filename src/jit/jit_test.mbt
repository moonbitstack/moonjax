///|
test "jit caches compilation and lowers to moonggml" {
  let compiled = @jit.jit(
    fn(args) {
      let x = args[0]
      [x * x + @spec.Tensor::scalar(2.0) * x]
    },
    donate_argnums=[0],
  )
  let a = @spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  let r1 = compiled.call([a])[0].to_doubles()
  assert_true(compiled.used_ggml())
  let r2 = compiled.call([a])[0].to_doubles()
  assert_eq(compiled.compile_count(), 1)
  assert_true((r1[0] - 3.0).abs() < 1.0e-5)
  assert_true((r1[1] - 8.0).abs() < 1.0e-5)
  assert_true((r2[2] - 15.0).abs() < 1.0e-5)

  let pm = @jit.pmap(z => z + @spec.Tensor::scalar(1.0), a).to_doubles()
  assert_true((pm[0] - 2.0).abs() < 1.0e-6)
}
