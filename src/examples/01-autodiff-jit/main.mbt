///|
fn rosenbrock(x : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  let one = @spec.Tensor::scalar(1.0)
  let hundred = @spec.Tensor::scalar(100.0)
  let e0 = @spec.Tensor::from_array([1.0, 0.0], shape=[1, 2])
  let e1 = @spec.Tensor::from_array([0.0, 1.0], shape=[1, 2])
  let xv = x.reshape([2, 1])
  let x0 = e0.matmul(xv).reshape([])
  let x1 = e1.matmul(xv).reshape([])
  let t1 = one - x0
  let t2 = x1 - x0 * x0
  t1 * t1 + hundred * t2 * t2
}

///|
fn main {
  try {
    let x = @spec.Tensor::from_array([1.2, 1.5], shape=[2])
    let (v, g) = @moonjax.value_and_grad(rosenbrock, x)
    let gs = g.to_doubles()
    let h = @moonjax.hessian(rosenbrock, x).to_doubles()
    let compiled = @moonjax.jit(args => {
      let z = args[0]
      [z * z + @spec.Tensor::scalar(3.0) * z]
    })
    let js = compiled.call([x])[0].to_doubles()
    println(
      "01-autodiff-jit OK: rosen=\{v.item()}, grad=(\{gs[0]}, \{gs[1]}), h00=\{h[0]}, jit=(\{js[0]}, \{js[1]}), ggml=\{compiled.used_ggml()}",
    )
  } catch {
    err => abort("example failed: \{err}")
  }
}
