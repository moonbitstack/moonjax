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
      "{\"id\":\"v\{v.id}\",\"op\":\"in\",\"detail\":\"x : f64\",\"shape\":\"\{sh}\",\"kind\":\"in\"}",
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
