// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Lexical automatic mixed-precision policy (`torch.amp.autocast` / JAX `compute_dtype`).
#derive(Eq, @debug.Debug)
pub(all) struct AutocastPolicy {
  compute_dtype : @spec.DType
  accum_dtype : @spec.DType
}

///|
let autocast_stack : Array[AutocastPolicy] = []

///|
/// Returns the currently active `AutocastPolicy`, if inside `with_autocast`.
pub fn current_autocast() -> AutocastPolicy? {
  if autocast_stack.is_empty() {
    None
  } else {
    Some(autocast_stack[autocast_stack.length() - 1])
  }
}

///|
/// Executes `body` under a lexically scoped mixed-precision policy.
/// Matrix-multiply ops cast to `compute_dtype`; reductions/softmax/loss accumulate in `accum_dtype`.
pub fn[R] with_autocast(
  compute_dtype~ : @spec.DType = @spec.Bf16,
  accum_dtype~ : @spec.DType = @spec.F32,
  body : () -> R raise @spec.Refused,
) -> R raise @spec.Refused {
  autocast_stack.push({ compute_dtype, accum_dtype, })
  defer {
    let _ = autocast_stack.pop()
  }
  body()
}

///|
/// Selects dtype for a given operation category under the active `AutocastPolicy`.
pub fn autocast_dtype(
  is_reduction~ : Bool = false,
  fallback~ : @spec.DType = @spec.F64,
) -> @spec.DType {
  match current_autocast() {
    Some(p) => if is_reduction { p.accum_dtype } else { p.compute_dtype }
    None => fallback
  }
}

///|
priv struct JaxprBuilder {
  lv : Int32
  mut next_id : Int32
  vars : Map[Int32, @ir.Var]
  eqns : Array[@ir.Eqn]
}

///|
fn JaxprBuilder::fresh_var(
  self : JaxprBuilder,
  aval : @spec.ShapedArray,
) -> (@spec.Tensor, @ir.Var) {
  let id = self.next_id
  self.next_id = self.next_id + 1
  let v : @ir.Var = { id, aval, }
  self.vars[id] = v
  (@spec.Traced({ id, level: self.lv, aval, }), v)
}

///|
fn JaxprBuilder::atom_of(
  self : JaxprBuilder,
  t : @spec.Tensor,
) -> @ir.Atom raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.vars.get(h.id) {
        Some(v) => @ir.Var(v)
        None => raise @spec.TraceEscape("missing jaxpr var \{h.id}")
      }
    Eager(nd) =>
      if nd.size() == 1 {
        @ir.Lit(
          (nd.to_doubles() catch { err => raise @spec.ShapeMismatch("\{err}") })[0],
          t.aval(),
        )
      } else {
        raise @spec.TraceEscape("non-scalar literal inside jaxpr trace")
      }
    Symbolic(_) => raise @spec.TraceEscape("unexpected symbolic tensor")
    Traced(h) => raise @spec.TraceEscape("leaked outer trace level \{h.level}")
  }
}

///|
impl @spec.TraceHandler for JaxprBuilder with fn level(self) {
  self.lv
}

///|
impl @spec.TraceHandler for JaxprBuilder with fn apply_prim(self, op, args) {
  let atoms : Array[@ir.Atom] = []
  let sym_args : Array[@spec.Tensor] = []
  for a in args {
    atoms.push(self.atom_of(a))
    sym_args.push(@spec.Symbolic(a.aval()))
  }
  let out_aval = @spec.infer_aval(op, sym_args)
  let (out_t, out_v) = self.fresh_var(out_aval)
  self.eqns.push({
    prim: @ir.prim_op_to_meta(op),
    inputs: atoms,
    outputs: [out_v],
  })
  out_t
}

///|
/// Traces a MoonBit function into a typed SSA `@ir.Jaxpr` over the 12 meta-primitives.
pub fn make_jaxpr(
  f : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused,
  example_avals : Array[@spec.ShapedArray],
) -> @ir.Jaxpr raise @spec.Refused {
  let lv = @spec.current_level() + 1
  let jb : JaxprBuilder = { lv, next_id: 0, vars: Map([]), eqns: [], }
  @spec.push_handler(jb)
  defer @spec.pop_handler()
  let invars : Array[@ir.Var] = []
  let in_tensors : Array[@spec.Tensor] = []
  for av in example_avals {
    let (t, v) = jb.fresh_var(av)
    invars.push(v)
    in_tensors.push(t)
  }
  let out_ts = f(in_tensors)
  let outvars : Array[@ir.Var] = []
  for ot in out_ts {
    match jb.atom_of(ot) {
      Var(v) => outvars.push(v)
      Lit(x, sh) => {
        let (_, lv_v) = jb.fresh_var(sh)
        jb.eqns.push({
          prim: @ir.Unary(@ir.StopGrad),
          inputs: [@ir.Lit(x, sh)],
          outputs: [lv_v],
        })
        outvars.push(lv_v)
      }
    }
  }
  @ir.Jaxpr::new(invars, jb.eqns, outvars)
}
