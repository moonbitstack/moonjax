// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Typed SSA variable carrying an identifier and abstract `ShapedArray`.
#derive(Eq, @debug.Debug)
pub(all) struct Var {
  id : Int32
  aval : @spec.ShapedArray
}

///|
/// Operand atom inside an SSA `Eqn`: variable reference or scalar/broadcast literal.
#derive(Eq, @debug.Debug)
pub(all) enum Atom {
  Var(Var)
  Lit(Double, @spec.ShapedArray)
}

///|
/// Returns the abstract shape/dtype descriptor of this atom.
pub fn Atom::aval(self : Atom) -> @spec.ShapedArray {
  match self {
    Var(v) => v.aval
    Lit(_, a) => a
  }
}

///|
/// Single SSA equation binding `outputs = prim(inputs)`.
#derive(Eq, @debug.Debug)
pub(all) struct Eqn {
  prim : MetaPrim
  inputs : Array[Atom]
  outputs : Array[Var]
}

///|
/// Closed typed SSA program representation (`Jaxpr`).
#derive(Eq, @debug.Debug)
pub(all) struct Jaxpr {
  invars : Array[Var]
  eqns : Array[Eqn]
  outvars : Array[Var]
}

///|
/// Constructs a `Jaxpr` from input variables, SSA equations, and output variables.
pub fn Jaxpr::new(
  invars : Array[Var],
  eqns : Array[Eqn],
  outvars : Array[Var],
) -> Jaxpr {
  { invars, eqns, outvars, }
}

///|
/// Dead-code elimination over SSA `Jaxpr` equations.
pub fn Jaxpr::dce(self : Jaxpr) -> Jaxpr {
  let needed : Map[Int32, Bool] = Map([])
  for v in self.outvars {
    needed[v.id] = true
  }
  let kept_rev : Array[Eqn] = []
  let mut i = self.eqns.length() - 1
  while i >= 0 {
    let eqn = self.eqns[i]
    let mut used = false
    for o in eqn.outputs {
      if needed.contains(o.id) {
        used = true
      }
    }
    if used {
      kept_rev.push(eqn)
      for inp in eqn.inputs {
        match inp {
          Var(v) => needed[v.id] = true
          Lit(_, _) => ()
        }
      }
    }
    i = i - 1
  }
  let eqns : Array[Eqn] = []
  let mut j = kept_rev.length() - 1
  while j >= 0 {
    eqns.push(kept_rev[j])
    j = j - 1
  }
  { invars: self.invars, eqns, outvars: self.outvars, }
}

///|
/// Common subexpression elimination on pure `Jaxpr` equations.
pub fn Jaxpr::cse(self : Jaxpr) -> Jaxpr {
  let seen : Map[String, Var] = Map([])
  let remap : Map[Int32, Var] = Map([])
  let resolve = fn(a : Atom) -> Atom {
    match a {
      Var(v) =>
        match remap.get(v.id) {
          Some(nv) => Var(nv)
          None => Var(v)
        }
      Lit(x, s) => Lit(x, s)
    }
  }
  let eqns : Array[Eqn] = []
  for eqn in self.eqns {
    let inputs = eqn.inputs.map(resolve)
    if eqn.outputs.length() == 1 {
      let key = "\{@debug.to_string(eqn.prim)}|\{@debug.to_string(inputs)}"
      match seen.get(key) {
        Some(prev_v) => remap[eqn.outputs[0].id] = prev_v
        None => {
          seen[key] = eqn.outputs[0]
          eqns.push({ prim: eqn.prim, inputs, outputs: eqn.outputs, })
        }
      }
    } else {
      eqns.push({ prim: eqn.prim, inputs, outputs: eqn.outputs, })
    }
  }
  let outvars = self.outvars.map(fn(v) { remap.get(v.id).unwrap_or(v) })
  { invars: self.invars, eqns, outvars, }
}

///|
/// Renders human-readable SSA IR text.
pub fn Jaxpr::pretty(self : Jaxpr) -> String {
  let buf = StringBuilder()
  buf.write_string("jaxpr(")
  for i = 0; i < self.invars.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string(
      "v\{self.invars[i].id}:\{@debug.to_string(self.invars[i].aval.shape)}",
    )
  }
  buf.write_string(") {\n")
  for eqn in self.eqns {
    buf.write_string("  ")
    for i = 0; i < eqn.outputs.length(); i = i + 1 {
      if i > 0 {
        buf.write_string(", ")
      }
      buf.write_string("v\{eqn.outputs[i].id}")
    }
    buf.write_string(" = \{@debug.to_string(eqn.prim)}(")
    for i = 0; i < eqn.inputs.length(); i = i + 1 {
      if i > 0 {
        buf.write_string(", ")
      }
      match eqn.inputs[i] {
        Var(v) => buf.write_string("v\{v.id}")
        Lit(x, _) => buf.write_string("\{x}")
      }
    }
    buf.write_string(")\n")
  }
  buf.write_string("  return ")
  for i = 0; i < self.outvars.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(", ")
    }
    buf.write_string("v\{self.outvars[i].id}")
  }
  buf.write_string("\n}")
  buf.to_string()
}

///|
/// Serializes a `Jaxpr` to deterministic JSON for offline export and edge runtime handoff.
pub fn Jaxpr::to_json(self : Jaxpr) -> String {
  let buf = StringBuilder()
  buf.write_string("{\"invars\":[")
  for i = 0; i < self.invars.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(",")
    }
    let v = self.invars[i]
    buf.write_string(
      "{\"id\":\{v.id},\"shape\":\{@debug.to_string(v.aval.shape)}}",
    )
  }
  buf.write_string("],\"eqns\":[")
  for i = 0; i < self.eqns.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(",")
    }
    let e = self.eqns[i]
    let pname = @debug.to_string(e.prim).replace_all(old="\"", new="'")
    buf.write_string("{\"prim\":\"\{pname}\",\"outputs\":[")
    for j = 0; j < e.outputs.length(); j = j + 1 {
      if j > 0 {
        buf.write_string(",")
      }
      buf.write_string("\{e.outputs[j].id}")
    }
    buf.write_string("]}")
  }
  buf.write_string("],\"outvars\":[")
  for i = 0; i < self.outvars.length(); i = i + 1 {
    if i > 0 {
      buf.write_string(",")
    }
    buf.write_string("\{self.outvars[i].id}")
  }
  buf.write_string("]}")
  buf.to_string()
}

///|
/// Evaluates a `Jaxpr` using `Tensor` operations (dispatches through active trace stack if traced).
pub fn eval_jaxpr(
  jaxpr : Jaxpr,
  args : ArrayView[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  if args.length() != jaxpr.invars.length() {
    raise @spec.InvalidArgument(
      "jaxpr expected \{jaxpr.invars.length()} inputs, got \{args.length()}",
    )
  }
  let env : Map[Int32, @spec.Tensor] = Map([])
  for i = 0; i < jaxpr.invars.length(); i = i + 1 {
    env[jaxpr.invars[i].id] = args[i]
  }
  let read_atom = fn(a : Atom) -> @spec.Tensor raise @spec.Refused {
    match a {
      Var(v) =>
        match env.get(v.id) {
          Some(t) => t
          None => raise @spec.TraceEscape("unbound jaxpr var v\{v.id}")
        }
      Lit(x, sh) =>
        if sh.shape.length() == 0 {
          @spec.Tensor::scalar(x)
        } else {
          let vals = Array::make(sh.size(), x)
          @spec.Tensor::from_array(vals, shape=sh.shape, dtype=sh.dtype)
        }
    }
  }
  for eqn in jaxpr.eqns {
    let ins : Array[@spec.Tensor] = []
    for a in eqn.inputs {
      ins.push(read_atom(a))
    }
    match eqn.prim {
      Cond(true_br~, false_br~) => {
        let pred = ins[0].item() > 0.0
        let branch_args = ins[1:].to_owned()
        let res = if pred {
          eval_jaxpr(true_br, branch_args[:])
        } else {
          eval_jaxpr(false_br, branch_args[:])
        }
        for i = 0; i < eqn.outputs.length(); i = i + 1 {
          env[eqn.outputs[i].id] = res[i]
        }
      }
      Scan(body~, length~) => {
        let mut carry = ins[0]
        let xs = ins[1:]
        for step = 0; step < length; step = step + 1 {
          let step_args : Array[@spec.Tensor] = [carry]
          for x in xs {
            step_args.push(x)
          }
          let res = eval_jaxpr(body, step_args[:])
          carry = res[0]
        }
        env[eqn.outputs[0].id] = carry
      }
      Collective(AllReduceSum) => env[eqn.outputs[0].id] = ins[0]
      Collective(AllGather) => env[eqn.outputs[0].id] = ins[0]
      Cast(dt) => env[eqn.outputs[0].id] = ins[0].cast(dtype=dt)
      other => {
        let pop = meta_to_prim_op(other)
        env[eqn.outputs[0].id] = @spec.dispatch_prim(pop, ins)
      }
    }
  }
  let outs : Array[@spec.Tensor] = []
  for v in jaxpr.outvars {
    match env.get(v.id) {
      Some(t) => outs.push(t)
      None => raise @spec.TraceEscape("unbound output var v\{v.id}")
    }
  }
  outs
}
