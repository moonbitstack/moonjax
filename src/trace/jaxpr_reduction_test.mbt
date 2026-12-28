///|
test "make_jaxpr reduces with dce and cse and evaluates" {
  let jp = @trace.make_jaxpr(
    args => {
      let a = args[0]
      let _dead = a + a
      let b = a * a
      let c = a * a
      [a + b + c]
    },
    [@spec.ShapedArray::new([2])],
  )
  assert_eq(jp.eqns.length(), 5)
  let reduced = jp.dce().cse()
  assert_eq(reduced.eqns.length(), 3)
  let text = reduced.pretty()
  assert_true(text.contains("jaxpr(v0:[2])"))
  assert_true(text.contains("Binary(Mul)"))
  let out = @ir.eval_jaxpr(reduced, [
    @spec.Tensor::from_array([2.0, 3.0], shape=[2]),
  ])
  let vals = out[0].to_doubles()
  assert_true((vals[0] - 10.0).abs() < 1.0e-12)
  assert_true((vals[1] - 21.0).abs() < 1.0e-12)
}

///|
test "make_jaxpr output matches eager evaluation" {
  let jp = @trace.make_jaxpr(
    args => {
      let x = args[0]
      [x.tanh() * x - x]
    },
    [@spec.ShapedArray::new([3])],
  )
  let input = @spec.Tensor::from_array([-0.5, 0.25, 1.5], shape=[3])
  let traced = @ir.eval_jaxpr(jp, [input])[0].to_doubles()
  let eager = (input.tanh() * input - input).to_doubles()
  for i = 0; i < 3; i = i + 1 {
    assert_true((traced[i] - eager[i]).abs() < 1.0e-12)
  }
}
