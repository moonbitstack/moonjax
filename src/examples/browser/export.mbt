///|
fn result_json_at(id : String, transform : String, x : Array[Double]) -> String {
  let f = fn(z : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
    apply_fn(id, z)
  }
  let xin = @spec.Tensor::from_array(x, shape=[2]) catch {
    _ => @spec.Tensor::scalar(0.0)
  }
  let value = apply_fn(id, xin).item() catch { _ => 0.0 }
  let jp = trace_of(id)
  let cols : Array[(String, Array[Double])] = match transform {
    "jvp" => {
      let v = @spec.Tensor::from_array([1.0, 0.5], shape=[2]) catch { _ => xin }
      let (p, d) = try {
        let (y, dy) = @trace.jvp(f, xin, v)
        (y.item(), dy.to_doubles())
      } catch {
        _ => (value, [0.0, 0.0])
      }
      [("primal f(x)", [p]), ("tangent Dy·v, v = (1, 0.5)", d)]
    }
    "vjp" => {
      let (p, g) = try {
        let (y, pb) = @trace.vjp(f, xin)
        (y.item(), pb(@spec.Tensor::scalar(1.0)).to_doubles())
      } catch {
        _ => (value, [0.0, 0.0])
      }
      [("primal f(x)", [p]), ("pullback β·∇f, β = 1", g)]
    }
    "hessian" => {
      let h = @trace.hessian(f, xin).to_doubles() catch {
        _ => [0.0, 0.0, 0.0, 0.0]
      }
      let h0 = if h.length() > 0 { h[0] } else { 0.0 }
      let h1 = if h.length() > 1 { h[1] } else { 0.0 }
      let h3 = if h.length() > 3 { h[3] } else { 0.0 }
      [
        ("H₁₁", [h0]),
        ("H₁₂ = H₂₁", [h1]),
        ("H₂₂", [h3]),
        ("trace H", [h0 + h3]),
      ]
    }
    "vmap" => {
      let pts = batch_from(x)
      let flat : Array[Double] = []
      for p in pts {
        flat.push(p[0])
        flat.push(p[1])
      }
      let xb = @spec.Tensor::from_array(flat, shape=[3, 2]) catch { _ => xin }
      let grads = @trace.vmap(z => @trace.grad(f, z), xb).to_doubles() catch {
        _ => []
      }
      let lanes : Array[(String, Array[Double])] = []
      for i = 0; i < 3; i = i + 1 {
        let gx = if grads.length() > i * 2 { grads[i * 2] } else { 0.0 }
        let gy = if grads.length() > i * 2 + 1 { grads[i * 2 + 1] } else { 0.0 }
        lanes.push(("lane \{i + 1} · (\{pts[i][0]}, \{pts[i][1]})", [gx, gy]))
      }
      lanes
    }
    _ => {
      let g = @trace.grad(f, xin).to_doubles() catch { _ => [0.0, 0.0] }
      let gx = if g.length() > 0 { g[0] } else { 0.0 }
      let gy = if g.length() > 1 { g[1] } else { 0.0 }
      [("∂f/∂x₁", [gx]), ("∂f/∂x₂", [gy])]
    }
  }
  let sb = StringBuilder()
  sb.write_string(
    "{\"fn\":\"\{json_escape(id)}\",\"transform\":\"\{json_escape(transform)}\",\"formula\":\"\{json_escape(formula_of(id))}\",\"x\":",
  )
  sb.write_string(json_strings(x))
  sb.write_string(",\"value\":")
  sb.write_string(json_num(value))
  sb.write_string(",\"columns\":")
  sb.write_string(columns_json(cols))
  sb.write_string(",\"jaxpr\":\"\{json_escape(jp.pretty())}\",\"graph\":")
  sb.write_string(graph_json(jp))
  sb.write_string("}")
  sb.to_string()
}

///|
fn is_finite(v : Double) -> Bool {
  v == v && v != 1.0 / 0.0 && v != -1.0 / 0.0
}

///|
#export_name("moonjax_run")
pub fn run(fn_id : String, transform : String) -> String {
  result_json_at(fn_id, transform, default_point(fn_id))
}

///|
#export_name("moonjax_run_at")
pub fn run_at(
  fn_id : String,
  transform : String,
  x1 : Double,
  x2 : Double,
) -> String {
  let x = if is_finite(x1) && is_finite(x2) {
    [x1, x2]
  } else {
    default_point(fn_id)
  }
  result_json_at(fn_id, transform, x)
}

///|
#export_name("moonjax_point")
pub fn point(fn_id : String, x1 : Double, x2 : Double) -> String {
  let (v, gx, gy) = try {
    let x = @spec.Tensor::from_array([x1, x2], shape=[2])
    let (y, g) = @trace.value_and_grad(z => apply_fn(fn_id, z), x)
    let gd = g.to_doubles()
    (y.item(), gd[0], gd[1])
  } catch {
    _ => (0.0, 0.0, 0.0)
  }
  "{\"f\":\{json_num(v)},\"gx\":\{json_num(gx)},\"gy\":\{json_num(gy)}}"
}

///|
#export_name("moonjax_field")
pub fn field(fn_id : String, nx : Int32, ny : Int32) -> String {
  let sb = StringBuilder()
  sb.write_string("{\"nx\":\{nx},\"ny\":\{ny},\"f\":[")
  let mut first = true
  for j = 0; j < ny; j = j + 1 {
    for i = 0; i < nx; i = i + 1 {
      let px = -2.2 + 4.4 * i.to_double() / (nx - 1).to_double()
      let py = 1.9 - 3.8 * j.to_double() / (ny - 1).to_double()
      let (v, gx, gy) = try {
        let x = @spec.Tensor::from_array([px, py], shape=[2])
        let (y, g) = @trace.value_and_grad(z => apply_fn(fn_id, z), x)
        let gd = g.to_doubles()
        (y.item(), gd[0], gd[1])
      } catch {
        _ => (0.0, 0.0, 0.0)
      }
      if !first {
        sb.write_string(",")
      }
      first = false
      sb.write_string("[\{json_num(v)},\{json_num(gx)},\{json_num(gy)}]")
    }
  }
  sb.write_string("]}")
  sb.to_string()
}
