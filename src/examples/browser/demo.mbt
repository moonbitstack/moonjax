///|
fn json_escape(s : String) -> String {
  let sb = StringBuilder()
  for c in s {
    match c {
      '"' => sb.write_string("\\\"")
      '\\' => sb.write_string("\\\\")
      '\n' => sb.write_string("\\n")
      '\r' => sb.write_string("\\r")
      '\t' => sb.write_string("\\t")
      _ => sb.write_char(c)
    }
  }
  sb.to_string()
}

///|
fn json_num(v : Double) -> String {
  if v != v || v == 1.0 / 0.0 || v == -1.0 / 0.0 {
    "null"
  } else {
    v.to_string()
  }
}

///|
fn json_strings(xs : Array[Double]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i, v in xs {
    if i > 0 {
      sb.write_string(",")
    }
    sb.write_string(json_num(v))
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn formula_of(id : String) -> String {
  match id {
    "double_well" =>
      "f(x) = (‖x‖² − 1.2)² + 0.15‖x‖² + 0.35(x₁ + x₂)"
    "saddle" => "f(x) = ‖x‖² − 0.9 (x₁ + x₂)²"
    "waves" => "f(x) = Σ e^{0.2xᵢ} sin(1.6xᵢ) + 0.1‖x‖²"
    _ => "f(x) = tanh(‖x‖²) · (x₁ + x₂)"
  }
}

///|
fn default_point(id : String) -> Array[Double] {
  match id {
    "double_well" => [1.2, 1.5]
    "saddle" => [0.9, -1.1]
    "waves" => [0.6, -0.8]
    _ => [1.2, -0.7]
  }
}

///|
fn batch_from(x : Array[Double]) -> Array[Array[Double]] {
  [[x[0], x[1]], [x[0] + 0.4, x[1] + 0.3], [x[0] - 0.5, x[1] + 0.2]]
}

///|
fn apply_fn(id : String, x : @spec.Tensor) -> @spec.Tensor raise @spec.Refused {
  let q = (x * x).sum()
  let s = x.sum()
  match id {
    "double_well" => {
      let t = q - @spec.Tensor::scalar(1.2)
      t * t + @spec.Tensor::scalar(0.15) * q + @spec.Tensor::scalar(0.35) * s
    }
    "saddle" => q - @spec.Tensor::scalar(0.9) * s * s
    "waves" =>
      ((@spec.Tensor::scalar(0.2) * x).exp() *
      (@spec.Tensor::scalar(1.6) * x).sin()).sum() +
      @spec.Tensor::scalar(0.1) * q
    _ => q.tanh() * s
  }
}

///|
fn unary_name(u : @ir.UnaryOp) -> String {
  match u {
    Neg => "neg"
    Exp => "exp"
    Log => "log"
    Tanh => "tanh"
    Sin => "sin"
    Cos => "cos"
    Sqrt => "sqrt"
    Abs => "abs"
    Relu => "relu"
    Sigmoid => "sigmoid"
    StopGrad => "stop_grad"
    Pow(_) => "pow"
    Softplus => "softplus"
    Log1p => "log1p"
    Expm1 => "expm1"
  }
}

///|
fn prim_name(p : @ir.MetaPrim) -> String {
  match p {
    Unary(_) => "unary"
    Binary(_) => "binary"
    Select => "select"
    Cast(_) => "cast"
    Reindex(_) => "reindex"
    Reduce(_) => "reduce"
    DotGeneral(..) => "dot_general"
    Linalg(_) => "linalg"
    Cond(..) => "cond"
    Scan(..) => "scan"
    CustomDiff(_) => "custom_diff"
    Collective(_) => "collective"
  }
}

///|
fn prim_detail(p : @ir.MetaPrim) -> String {
  match p {
    Unary(u) => unary_name(u)
    Binary(b) =>
      match b {
        Add => "add"
        Sub => "sub"
        Mul => "mul"
        Div => "div"
        LogSumExpPair => "logsumexp_pair"
      }
    Select => "select"
    Cast(_) => "cast"
    Reindex(r) =>
      match r {
        Reshape(_) => "reshape"
        Transpose(_) => "transpose"
        Broadcast(_) => "broadcast"
        Slice(..) => "slice"
        Concat(..) => "concat"
        Pad(..) => "pad"
        Gather(..) => "gather"
        ScatterAdd(..) => "scatter_add"
      }
    Reduce(r) =>
      match r {
        Sum(_) => "sum"
        Mean(_) => "mean"
        LogSumExp(_) => "logsumexp"
        ReduceWindow(..) => "reduce_window"
      }
    DotGeneral(..) => "dot_general"
    Linalg(_) => "matmul"
    Cond(..) => "cond"
    Scan(..) => "scan"
    CustomDiff(..) => "custom"
    Collective(_) => "collective"
  }
}

///|
fn shape_label(a : @spec.ShapedArray) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i, d in a.shape {
    if i > 0 {
      sb.write_string(",")
    }
    sb.write_string("\{d}")
  }
  sb.write_string("]")
  sb.to_string()
}

///|
fn graph_json(jp : @ir.Jaxpr) -> String {
  let sb = StringBuilder()
  sb.write_string("{\"nodes\":[")
  let mut first = true
  for v in jp.invars {
    if !first {
      sb.write_string(",")
    }
    first = false
    let sh = shape_label(v.aval)
    sb.write_string(
      "{\"id\":\"v\{v.id}\",\"op\":\"in\",\"detail\":\"x : f64\{sh}\",\"shape\":\"\{sh}\",\"kind\":\"in\"}",
    )
  }
  for eqn in jp.eqns {
    for v in eqn.outputs {
      if !first {
        sb.write_string(",")
      }
      first = false
      let sh = shape_label(v.aval)
      sb.write_string(
        "{\"id\":\"v\{v.id}\",\"op\":\"\{prim_name(eqn.prim)}\",\"detail\":\"\{json_escape(prim_detail(eqn.prim))}\",\"shape\":\"\{sh}\",\"kind\":\"eqn\"}",
      )
    }
  }
  sb.write_string("],\"edges\":[")
  let mut efirst = true
  for eqn in jp.eqns {
    let target = if eqn.outputs.length() > 0 {
      "v\{eqn.outputs[0].id}"
    } else {
      ""
    }
    for atom in eqn.inputs {
      match atom {
        Var(v) => {
          if !efirst {
            sb.write_string(",")
          }
          efirst = false
          sb.write_string("[\"v\{v.id}\",\"\{target}\"]")
        }
        Lit(_, _) => ()
      }
    }
  }
  sb.write_string("],\"outputs\":[")
  for i, v in jp.outvars {
    if i > 0 {
      sb.write_string(",")
    }
    sb.write_string("\"v\{v.id}\"")
  }
  sb.write_string("]}")
  sb.to_string()
}

///|
fn trace_of(id : String) -> @ir.Jaxpr {
  @trace.make_jaxpr(args => [apply_fn(id, args[0])], [
    @spec.ShapedArray::new([2]),
  ]) catch {
    _ => @ir.Jaxpr::new([], [], [])
  }
}

///|
fn columns_json(cols : Array[(String, Array[Double])]) -> String {
  let sb = StringBuilder()
  sb.write_string("[")
  for i, pair in cols {
    if i > 0 {
      sb.write_string(",")
    }
    let (label, values) = pair
    sb.write_string("{\"label\":\"\{json_escape(label)}\",\"values\":")
    sb.write_string(json_strings(values))
    sb.write_string("}")
  }
  sb.write_string("]")
  sb.to_string()
}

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
      let res = try {
        let (y, dy) = @trace.jvp(f, xin, v)
        (y.item(), dy.to_doubles())
      } catch {
        _ => (value, [0.0, 0.0])
      }
      let (p, d) = res
      [("primal f(x)", [p]), ("tangent Dy·v, v = (1, 0.5)", d)]
    }
    "vjp" => {
      let res = try {
        let (y, pb) = @trace.vjp(f, xin)
        let g = pb(@spec.Tensor::scalar(1.0)).to_doubles()
        (y.item(), g)
      } catch {
        _ => (value, [0.0, 0.0])
      }
      let (p, g) = res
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
        let px = pts[i][0]
        let py = pts[i][1]
        lanes.push(("lane \{i + 1} · (\{px}, \{py})", [gx, gy]))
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
  let res = try {
    let x = @spec.Tensor::from_array([x1, x2], shape=[2])
    let (y, g) = @trace.value_and_grad(z => apply_fn(fn_id, z), x)
    let gd = g.to_doubles()
    (y.item(), gd[0], gd[1])
  } catch {
    _ => (0.0, 0.0, 0.0)
  }
  let (v, gx, gy) = res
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
      let res = try {
        let x = @spec.Tensor::from_array([px, py], shape=[2])
        let (y, g) = @trace.value_and_grad(z => apply_fn(fn_id, z), x)
        let gd = g.to_doubles()
        (y.item(), gd[0], gd[1])
      } catch {
        _ => (0.0, 0.0, 0.0)
      }
      let (v, gx, gy) = res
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
