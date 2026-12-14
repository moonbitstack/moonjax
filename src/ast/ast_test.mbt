///|
test "ast generator: pytree" {
  let src =
    #|#jax.pytree
    #|pub struct Params {
    #|  w : @spec.Tensor
    #|  b : @spec.Tensor
    #|}
  let decls = @gen.read("sample.mbt", src)
  let py_code = @gen.Generator::generate(@ast.PytreeGenerator::new(), decls).to_string()
  assert_true(py_code.contains("impl @spec.Pytree for Params"))
}

///|
test "ast generator: jax.fn" {
  let src =
    #|#jax.fn
    #|pub fn square_t(x : @spec.Tensor) -> @spec.Tensor {
    #|  x * x
    #|}
  let decls = @gen.read("sample.mbt", src)
  let fn_code = @gen.Generator::generate(@ast.FnGenerator::new(), decls).to_string()
  assert_true(fn_code.contains("square_t_jaxpr"))
}

///|
test "ast generator: exact analytical jax.grad" {
  let src =
    #|#jax.grad
    #|pub fn poly(x : Double) -> Double {
    #|  x * x + 3.0 * x
    #|}
  let decls = @gen.read("sample.mbt", src)
  let grad_code = @gen.Generator::generate(@ast.GradGenerator::new(), decls).to_string()
  assert_true(grad_code.contains("poly_grad"))
  assert_true(!grad_code.contains("1.0e-6"))
  assert_true(grad_code.contains("1.0 * x"))
  assert_true(grad_code.contains("x * 1.0"))
}
