///|
/// Compile-time `#jax.pytree` generator emitting `impl Pytree for Struct`.
pub struct PytreeGenerator {
  _unit : Unit
}

///|
/// Creates a `#jax.pytree` generator instance.
pub fn PytreeGenerator::new() -> PytreeGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for PytreeGenerator with fn name(_self) {
  "jax.pytree"
}

///|
pub impl @gen.Generator for PytreeGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  for d in decls {
    match d {
      Struct(name~, fields~, attrs~, ..) =>
        if @attr.find(attrs, "jax.pytree") is Some(_) {
          let push_lines : Array[String] = []
          let child_defs : Array[String] = []
          let field_inits : Array[String] = []
          for i = 0; i < fields.length(); i = i + 1 {
            let f = fields[i]
            push_lines.push("  out.push(self.\{f.name})")
            child_defs.push("@spec.Leaf")
            field_inits.push("\{f.name}: leaves[\{i}]")
          }
          let body_flat = push_lines.join("\n")
          let defs_str = child_defs.join(", ")
          let inits_str = field_inits.join(", ")
          let code =
            #|///|
            #|pub impl @spec.Pytree for __NAME__ with fn flatten(self) {
            #|  let out : Array[@spec.Tensor] = []
            #|__FLAT__
            #|  (out, @spec.Node(kind="__NAME__", keys=[], children=[__DEFS__]))
            #|}
            #|
            #|///|
            #|pub impl @spec.Pytree for __NAME__ with fn unflatten(def, leaves) {
            #|  match def {
            #|    @spec.Node(kind="__NAME__", ..) => { __INITS__ }
            #|    _ => raise @spec.InvalidArgument("expected __NAME__ TreeDef")
            #|  }
            #|}
          let rendered = code
            .replace_all(old="__NAME__", new=name)
            .replace_all(old="__FLAT__", new=body_flat)
            .replace_all(old="__DEFS__", new=defs_str)
            .replace_all(old="__INITS__", new=inits_str)
          parts.push(@quote.items(rendered[:]).render())
        }
      _ => ()
    }
  }
  @quote.join(parts)
}

///|
/// Compile-time `#jax.fn` generator lowering annotated pure functions for `make_jaxpr`.
pub struct FnGenerator {
  _unit : Unit
}

///|
/// Creates a `#jax.fn` generator instance.
pub fn FnGenerator::new() -> FnGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for FnGenerator with fn name(_self) {
  "jax.fn"
}

///|
pub impl @gen.Generator for FnGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  for d in decls {
    match d {
      Func(name~, params~, attrs~, ..) =>
        if @attr.find(attrs, "jax.fn") is Some(_) {
          let n = params.length()
          let wrapper =
            #|///|
            #|pub fn __FN___jaxpr(avals : Array[@spec.ShapedArray]) -> @ir.Jaxpr raise @spec.Refused {
            #|  if avals.length() != __N__ {
            #|    raise @spec.InvalidArgument("expected __N__ input shapes")
            #|  }
            #|  @trace.make_jaxpr(fn(args) { [__FN__(args[0])] }, avals)
            #|}
          let rendered = wrapper
            .replace_all(old="__FN__", new=name)
            .replace_all(old="__N__", new="\{n}")
          parts.push(@quote.items(rendered[:]).render())
        }
      _ => ()
    }
  }
  @quote.join(parts)
}

///|
fn render_expr(e : @syntax.Expr) -> String {
  match e {
    @syntax.Constant(c~, ..) =>
      match c {
        @syntax.Double(s) | @syntax.Float(s) | @syntax.Int(s) => s
        _ => "0.0"
      }
    @syntax.Ident(id~, ..) =>
      match id.name {
        @syntax.Ident(name~) => name
        @syntax.Dot(pkg~, id~) => "@\{pkg}.\{id}"
      }
    @syntax.Group(expr~, ..) => "(\{render_expr(expr)})"
    @syntax.Unary(op~, expr~, ..) =>
      match op.name {
        @syntax.Ident(name="-") => "(-\{render_expr(expr)})"
        _ => render_expr(expr)
      }
    @syntax.Infix(op~, lhs~, rhs~, ..) => {
      let op_s = match op.name {
        @syntax.Ident(name~) => name
        @syntax.Dot(id~, ..) => id
      }
      "(\{render_expr(lhs)} \{op_s} \{render_expr(rhs)})"
    }
    @syntax.Apply(func~, args~, ..) => {
      let f_s = render_expr(func)
      let a_strs : Array[String] = []
      for a in args {
        a_strs.push(render_expr(a.value))
      }
      let joined = a_strs.join(", ")
      "\{f_s}(\{joined})"
    }
    @syntax.Sequence(last_expr~, ..) => render_expr(last_expr)
    _ => "0.0"
  }
}

///|
fn sym_diff(e : @syntax.Expr, wrt : String) -> String {
  match e {
    @syntax.Constant(..) => "0.0"
    @syntax.Ident(id~, ..) =>
      match id.name {
        @syntax.Ident(name~) => if name == wrt { "1.0" } else { "0.0" }
        _ => "0.0"
      }
    @syntax.Group(expr~, ..) => sym_diff(expr, wrt)
    @syntax.Sequence(last_expr~, ..) => sym_diff(last_expr, wrt)
    @syntax.Unary(op~, expr~, ..) =>
      match op.name {
        @syntax.Ident(name="-") => "(-\{sym_diff(expr, wrt)})"
        _ => "0.0"
      }
    @syntax.Infix(op~, lhs~, rhs~, ..) => {
      let op_s = match op.name {
        @syntax.Ident(name~) => name
        _ => "+"
      }
      let l = render_expr(lhs)
      let r = render_expr(rhs)
      let dl = sym_diff(lhs, wrt)
      let dr = sym_diff(rhs, wrt)
      match op_s {
        "+" => "(\{dl} + \{dr})"
        "-" => "(\{dl} - \{dr})"
        "*" => "((\{dl} * \{r}) + (\{l} * \{dr}))"
        "/" => "(((\{dl} * \{r}) - (\{l} * \{dr})) / (\{r} * \{r}))"
        _ => "0.0"
      }
    }
    @syntax.Apply(func~, args~, ..) =>
      if args.length() == 1 {
        let u_expr = args.head().unwrap().value
        let u = render_expr(u_expr)
        let du = sym_diff(u_expr, wrt)
        let fname = match func {
          @syntax.Ident(id~, ..) =>
            match id.name {
              @syntax.Ident(name~) => name
              @syntax.Dot(id~, ..) => id
            }
          _ => ""
        }
        match fname {
          "sin" => "(cos(\{u}) * \{du})"
          "cos" => "((-sin(\{u})) * \{du})"
          "exp" => "(exp(\{u}) * \{du})"
          "log" | "ln" => "(\{du} / \{u})"
          "sqrt" => "(\{du} / (2.0 * sqrt(\{u})))"
          "tanh" => "((1.0 - tanh(\{u}) * tanh(\{u})) * \{du})"
          _ => "0.0"
        }
      } else {
        "0.0"
      }
    _ => "0.0"
  }
}

///|
/// Compile-time `#jax.grad` generator emitting zero-Tape static analytical forward+reverse `.g.mbt` functions.
pub struct GradGenerator {
  _unit : Unit
}

///|
/// Creates a `#jax.grad` generator instance.
pub fn GradGenerator::new() -> GradGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for GradGenerator with fn name(_self) {
  "jax.grad"
}

///|
pub impl @gen.Generator for GradGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  for d in decls {
    match d {
      Func(name~, params~, attrs~, raw~, ..) =>
        if @attr.find(attrs, "jax.grad") is Some(_) {
          let p0 = if params.length() > 0 {
            params[0].name.unwrap_or("x")
          } else {
            "x"
          }
          let deriv_expr = match raw {
            @syntax.TopFuncDef(decl_body=@syntax.DeclBody(expr~), ..) =>
              sym_diff(expr, p0)
            _ => "0.0"
          }
          let code =
            #|///|
            #|pub fn __FN___grad(__P0__ : Double) -> (Double, Double) {
            #|  let y = __FN__(__P0__)
            #|  let dy = __DERIV__
            #|  (y, dy)
            #|}
          let rendered = code
            .replace_all(old="__FN__", new=name)
            .replace_all(old="__P0__", new=p0)
            .replace_all(old="__DERIV__", new=deriv_expr)
          parts.push(@quote.items(rendered[:]).render())
        }
      _ => ()
    }
  }
  @quote.join(parts)
}

///|
/// Compile-time `#jax.stateful` generator emitting `impl @tree.Stateful for Struct`.
pub struct StatefulGenerator {
  _unit : Unit
}

///|
/// Creates a `#jax.stateful` generator instance.
pub fn StatefulGenerator::new() -> StatefulGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for StatefulGenerator with fn name(_self) {
  "jax.stateful"
}

///|
pub impl @gen.Generator for StatefulGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  for d in decls {
    match d {
      Struct(name~, fields~, attrs~, ..) =>
        if @attr.find(attrs, "jax.stateful") is Some(_) {
          let push_lines : Array[String] = []
          let field_inits : Array[String] = []
          for i = 0; i < fields.length(); i = i + 1 {
            let f = fields[i]
            push_lines.push("  out.push((\"\{f.name}\", self.\{f.name}))")
            field_inits.push("\{f.name}: refs[\{i}].1")
          }
          let body_refs = push_lines.join("\n")
          let inits_str = field_inits.join(", ")
          let count = "\{fields.length()}"
          let code =
            #|///|
            #|pub impl @tree.Stateful for __NAME__ with fn state_refs(self) {
            #|  let out : Array[(String, @tree.VarRef[@spec.Tensor])] = []
            #|__REFS__
            #|  out
            #|}
            #|
            #|///|
            #|pub impl @tree.Stateful for __NAME__ with fn from_state_refs(refs) {
            #|  if refs.length() != __COUNT__ {
            #|    raise @spec.InvalidArgument("expected __COUNT__ state refs for __NAME__")
            #|  }
            #|  { __INITS__ }
            #|}
          let rendered = code
            .replace_all(old="__NAME__", new=name)
            .replace_all(old="__REFS__", new=body_refs)
            .replace_all(old="__COUNT__", new=count)
            .replace_all(old="__INITS__", new=inits_str)
          parts.push(@quote.items(rendered[:]).render())
        }
      _ => ()
    }
  }
  @quote.join(parts)
}

///|
/// Composite `#jax.*` generator running pytree, stateful, fn, and grad passes in order.
pub struct JaxGenerator {
  _unit : Unit
}

///|
/// Creates a composite `#jax.*` generator instance.
pub fn JaxGenerator::new() -> JaxGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for JaxGenerator with fn name(_self) {
  "jax"
}

///|
pub impl @gen.Generator for JaxGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  let p = @gen.Generator::generate(PytreeGenerator::new(), decls)
  if p.to_string().trim().length() > 0 {
    parts.push(p)
  }
  let s = @gen.Generator::generate(StatefulGenerator::new(), decls)
  if s.to_string().trim().length() > 0 {
    parts.push(s)
  }
  let f = @gen.Generator::generate(FnGenerator::new(), decls)
  if f.to_string().trim().length() > 0 {
    parts.push(f)
  }
  let g = @gen.Generator::generate(GradGenerator::new(), decls)
  if g.to_string().trim().length() > 0 {
    parts.push(g)
  }
  @quote.join(parts)
}
