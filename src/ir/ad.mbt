// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Linearized IR pair containing primal equations and residual tangent sub-Jaxpr.
pub struct LinearizedIr {
  primal : Jaxpr
  tangent : Jaxpr
  residuals : Array[Var]
}

///|
/// Single-pass symbolic forward linearization of an SSA `Jaxpr` (`jax.linearize` IR level).
/// Builds a primal program returning `(outputs, residuals)` and a linear tangent Jaxpr
/// consuming `(residuals, tangents)`.
pub fn linearize_ir(jaxpr : Jaxpr) -> LinearizedIr {
  let mut next_id = 0
  for v in jaxpr.invars {
    if v.id >= next_id {
      next_id = v.id + 1
    }
  }
  for e in jaxpr.eqns {
    for o in e.outputs {
      if o.id >= next_id {
        next_id = o.id + 1
      }
    }
  }
  let fresh = fn(aval : @spec.ShapedArray) -> Var {
    let v : Var = { id: next_id, aval, }
    next_id = next_id + 1
    v
  }
  let tan_map : Map[Int32, Var] = Map([])
  let tan_invars : Array[Var] = []
  for iv in jaxpr.invars {
    let tv = fresh(iv.aval)
    tan_map[iv.id] = tv
    tan_invars.push(tv)
  }
  let residuals : Array[Var] = []
  let res_seen : Map[Int32, Bool] = Map([])
  let save_res = fn(v : Var) {
    if !res_seen.contains(v.id) {
      res_seen[v.id] = true
      residuals.push(v)
    }
  }
  let tan_eqns : Array[Eqn] = []
  let tan_atom = fn(a : Atom) -> Atom {
    match a {
      Var(v) =>
        match tan_map.get(v.id) {
          Some(tv) => Var(tv)
          None => Lit(0.0, v.aval)
        }
      Lit(_, sh) => Lit(0.0, sh)
    }
  }
  for eqn in jaxpr.eqns {
    let ov = eqn.outputs[0]
    let tv = fresh(ov.aval)
    tan_map[ov.id] = tv
    match eqn.prim {
      Unary(Neg) =>
        tan_eqns.push({
          prim: Unary(Neg),
          inputs: [tan_atom(eqn.inputs[0])],
          outputs: [tv],
        })
      Unary(Exp) => {
        save_res(ov)
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [Var(ov), tan_atom(eqn.inputs[0])],
          outputs: [tv],
        })
      }
      Unary(Log) => {
        match eqn.inputs[0] {
          Var(xv) => save_res(xv)
          _ => ()
        }
        tan_eqns.push({
          prim: Binary(Div),
          inputs: [tan_atom(eqn.inputs[0]), eqn.inputs[0]],
          outputs: [tv],
        })
      }
      Binary(Add) =>
        tan_eqns.push({
          prim: Binary(Add),
          inputs: [tan_atom(eqn.inputs[0]), tan_atom(eqn.inputs[1])],
          outputs: [tv],
        })
      Binary(Sub) =>
        tan_eqns.push({
          prim: Binary(Sub),
          inputs: [tan_atom(eqn.inputs[0]), tan_atom(eqn.inputs[1])],
          outputs: [tv],
        })
      Binary(Mul) => {
        match eqn.inputs[0] {
          Var(a) => save_res(a)
          _ => ()
        }
        match eqn.inputs[1] {
          Var(b) => save_res(b)
          _ => ()
        }
        let t1 = fresh(ov.aval)
        let t2 = fresh(ov.aval)
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [tan_atom(eqn.inputs[0]), eqn.inputs[1]],
          outputs: [t1],
        })
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [eqn.inputs[0], tan_atom(eqn.inputs[1])],
          outputs: [t2],
        })
        tan_eqns.push({
          prim: Binary(Add),
          inputs: [Var(t1), Var(t2)],
          outputs: [tv],
        })
      }
      Binary(Div) => {
        match eqn.inputs[0] {
          Var(a) => save_res(a)
          _ => ()
        }
        match eqn.inputs[1] {
          Var(b) => save_res(b)
          _ => ()
        }
        let num1 = fresh(ov.aval)
        let num2 = fresh(ov.aval)
        let num = fresh(ov.aval)
        let den = fresh(ov.aval)
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [tan_atom(eqn.inputs[0]), eqn.inputs[1]],
          outputs: [num1],
        })
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [eqn.inputs[0], tan_atom(eqn.inputs[1])],
          outputs: [num2],
        })
        tan_eqns.push({
          prim: Binary(Sub),
          inputs: [Var(num1), Var(num2)],
          outputs: [num],
        })
        tan_eqns.push({
          prim: Binary(Mul),
          inputs: [eqn.inputs[1], eqn.inputs[1]],
          outputs: [den],
        })
        tan_eqns.push({
          prim: Binary(Div),
          inputs: [Var(num), Var(den)],
          outputs: [tv],
        })
      }
      Unary(StopGrad) =>
        tan_eqns.push({
          prim: Unary(StopGrad),
          inputs: [Lit(0.0, ov.aval)],
          outputs: [tv],
        })
      _ =>
        tan_eqns.push({
          prim: eqn.prim,
          inputs: eqn.inputs.map(tan_atom),
          outputs: [tv],
        })
    }
  }
  let primal_outs = jaxpr.outvars.copy()
  for rv in residuals {
    primal_outs.push(rv)
  }
  let tan_all_ins = residuals.copy()
  for tv in tan_invars {
    tan_all_ins.push(tv)
  }
  let tan_outs = jaxpr.outvars.map(fn(v) { tan_map.get(v.id).unwrap_or(v) })
  {
    primal: Jaxpr::new(jaxpr.invars, jaxpr.eqns, primal_outs),
    tangent: Jaxpr::new(tan_all_ins, tan_eqns, tan_outs),
    residuals,
  }
}

///|
/// Sparse reverse-mode transpose of a linear `Jaxpr` produced by `linearize_ir`.
pub fn transpose_ir(lin : LinearizedIr) -> Jaxpr {
  let cot_map : Map[Int32, Var] = Map([])
  let mut next_id = 10000
  for v in lin.tangent.invars {
    if v.id >= next_id {
      next_id = v.id + 1
    }
  }
  for e in lin.tangent.eqns {
    for o in e.outputs {
      if o.id >= next_id {
        next_id = o.id + 1
      }
    }
  }
  let fresh = fn(aval : @spec.ShapedArray) -> Var {
    let v : Var = { id: next_id, aval, }
    next_id = next_id + 1
    v
  }
  let cot_invars : Array[Var] = []
  for ov in lin.tangent.outvars {
    let cv = fresh(ov.aval)
    cot_map[ov.id] = cv
    cot_invars.push(cv)
  }
  let rev_eqns : Array[Eqn] = []
  let add_cot = fn(target_id : Int32, contrib : Var, aval : @spec.ShapedArray) {
    match cot_map.get(target_id) {
      Some(prev) => {
        let sum_v = fresh(aval)
        rev_eqns.push({
          prim: Binary(Add),
          inputs: [Var(prev), Var(contrib)],
          outputs: [sum_v],
        })
        cot_map[target_id] = sum_v
      }
      None => cot_map[target_id] = contrib
    }
  }
  let mut i = lin.tangent.eqns.length() - 1
  while i >= 0 {
    let eqn = lin.tangent.eqns[i]
    let ov = eqn.outputs[0]
    match cot_map.get(ov.id) {
      Some(g) =>
        match eqn.prim {
          Unary(Neg) =>
            match eqn.inputs[0] {
              Var(a) => {
                let ng = fresh(a.aval)
                rev_eqns.push({
                  prim: Unary(Neg),
                  inputs: [Var(g)],
                  outputs: [ng],
                })
                add_cot(a.id, ng, a.aval)
              }
              _ => ()
            }
          Binary(Add) => {
            match eqn.inputs[0] {
              Var(a) => add_cot(a.id, g, a.aval)
              _ => ()
            }
            match eqn.inputs[1] {
              Var(b) => add_cot(b.id, g, b.aval)
              _ => ()
            }
          }
          Binary(Sub) => {
            match eqn.inputs[0] {
              Var(a) => add_cot(a.id, g, a.aval)
              _ => ()
            }
            match eqn.inputs[1] {
              Var(b) => {
                let ng = fresh(b.aval)
                rev_eqns.push({
                  prim: Unary(Neg),
                  inputs: [Var(g)],
                  outputs: [ng],
                })
                add_cot(b.id, ng, b.aval)
              }
              _ => ()
            }
          }
          Binary(Mul) => {
            match eqn.inputs[0] {
              Var(a) => {
                let da = fresh(a.aval)
                rev_eqns.push({
                  prim: Binary(Mul),
                  inputs: [Var(g), eqn.inputs[1]],
                  outputs: [da],
                })
                add_cot(a.id, da, a.aval)
              }
              _ => ()
            }
            match eqn.inputs[1] {
              Var(b) => {
                let db = fresh(b.aval)
                rev_eqns.push({
                  prim: Binary(Mul),
                  inputs: [Var(g), eqn.inputs[0]],
                  outputs: [db],
                })
                add_cot(b.id, db, b.aval)
              }
              _ => ()
            }
          }
          Binary(Div) =>
            match eqn.inputs[0] {
              Var(a) => {
                let da = fresh(a.aval)
                rev_eqns.push({
                  prim: Binary(Div),
                  inputs: [Var(g), eqn.inputs[1]],
                  outputs: [da],
                })
                add_cot(a.id, da, a.aval)
              }
              _ => ()
            }
          _ => ()
        }
      None => ()
    }
    i = i - 1
  }
  let res_len = lin.residuals.length()
  let rev_ins = lin.residuals.copy()
  for cv in cot_invars {
    rev_ins.push(cv)
  }
  let rev_outs : Array[Var] = []
  for j = res_len; j < lin.tangent.invars.length(); j = j + 1 {
    let tv = lin.tangent.invars[j]
    rev_outs.push(cot_map.get(tv.id).unwrap_or(tv))
  }
  Jaxpr::new(rev_ins, rev_eqns, rev_outs)
}
