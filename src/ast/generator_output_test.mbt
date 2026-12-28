///|
test "pytree generator emits flatten and unflatten" {
  let src =
    #|#jax.pytree
    #|pub struct Point {
    #|  x : @spec.Tensor
    #|  y : @spec.Tensor
    #|}
  let decls = @gen.read("point.mbt", src)
  let code = @gen.Generator::generate(@ast.PytreeGenerator::new(), decls).to_string()
  assert_true(code.contains("impl @spec.Pytree for Point"))
  assert_true(code.contains("flatten"))
  assert_true(code.contains("unflatten"))
}

///|
test "fn generator lowers control flow and grad generator is analytical" {
  let fn_src =
    #|#jax.fn
    #|pub fn relu_t(x : @spec.Tensor) -> @spec.Tensor {
    #|  if x.sum() > 0.0 { x } else { x * x }
    #|}
  let fn_decls = @gen.read("relu.mbt", fn_src)
  let fn_code = @gen.Generator::generate(@ast.FnGenerator::new(), fn_decls).to_string()
  assert_true(fn_code.contains("relu_t_jaxpr"))

  let grad_src =
    #|#jax.grad
    #|pub fn cubic(x : Double) -> Double {
    #|  x * x * x
    #|}
  let grad_decls = @gen.read("cubic.mbt", grad_src)
  let grad_code = @gen.Generator::generate(
    @ast.GradGenerator::new(),
    grad_decls,
  ).to_string()
  assert_true(grad_code.contains("cubic_grad"))
  assert_true(!grad_code.contains("1.0e-6"))
}
