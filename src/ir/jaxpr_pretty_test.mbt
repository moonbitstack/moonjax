///|
test "primitive mapping and jaxpr pretty listing" {
  assert_eq(@ir.meta_to_prim_op(@ir.prim_op_to_meta(@spec.Add)), @spec.Add)
  assert_eq(@ir.meta_to_prim_op(@ir.prim_op_to_meta(@spec.Tanh)), @spec.Tanh)
  let aval = @spec.ShapedArray::new([2])
  let invar = @ir.Var::{ id: 0, aval, }
  let outvar = @ir.Var::{ id: 1, aval, }
  let eqn = @ir.Eqn::{
    prim: @ir.Unary(@ir.Tanh),
    inputs: [@ir.Var(invar)],
    outputs: [outvar],
  }
  let jp = @ir.Jaxpr::new([invar], [eqn], [outvar])
  let text = jp.pretty()
  assert_true(text.contains("v1 = Unary(Tanh)(v0)"))
  assert_true(text.contains("return v1"))
}
