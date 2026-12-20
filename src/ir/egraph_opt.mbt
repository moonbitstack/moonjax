///|
/// Algebraic expression node stored in `@egraph.EGraph` for saturation & numerical stabilization.
#derive(Eq, Hash, @debug.Debug)
pub(all) enum ExprOp {
  InVar(Int32)
  Const(UInt64)
  Neg
  Exp
  Log
  Add
  Sub
  Mul
  Div
  SumAll
  LogSumExpAll
  LogSumExpPair
  Softplus
  Log1p
  Expm1
}

///|
fn f64_bits(x : Double) -> UInt64 {
  x.reinterpret_as_uint64()
}

///|
fn bits_f64(b : UInt64) -> Double {
  b.reinterpret_as_double()
}

///|
fn stabilization_rewrites() -> Array[@egraph.Rewrite[ExprOp]] {
  let x : @egraph.Pat[ExprOp] = @egraph.PVar(0)
  let y : @egraph.Pat[ExprOp] = @egraph.PVar(1)
  let zero = @egraph.PApp(Const(f64_bits(0.0)), [])
  let one = @egraph.PApp(Const(f64_bits(1.0)), [])
  [
    // Algebraic simplification
    @egraph.Rewrite::new(
      "neg-neg",
      @egraph.PApp(Neg, [@egraph.PApp(Neg, [x])]),
      x,
    ),
    @egraph.Rewrite::new(
      "log-exp",
      @egraph.PApp(Log, [@egraph.PApp(Exp, [x])]),
      x,
    ),
    @egraph.Rewrite::new(
      "exp-log",
      @egraph.PApp(Exp, [@egraph.PApp(Log, [x])]),
      x,
    ),
    @egraph.Rewrite::new("add-zero-r", @egraph.PApp(Add, [x, zero]), x),
    @egraph.Rewrite::new("add-zero-l", @egraph.PApp(Add, [zero, x]), x),
    @egraph.Rewrite::new("mul-one-r", @egraph.PApp(Mul, [x, one]), x),
    @egraph.Rewrite::new("mul-one-l", @egraph.PApp(Mul, [one, x]), x),
    @egraph.Rewrite::new("sub-self", @egraph.PApp(Sub, [x, x]), zero),
    // Numerical stabilization (overflow/underflow elimination)
    @egraph.Rewrite::new(
      "log-sum-exp",
      @egraph.PApp(Log, [@egraph.PApp(SumAll, [@egraph.PApp(Exp, [x])])]),
      @egraph.PApp(LogSumExpAll, [x]),
    ),
    @egraph.Rewrite::new(
      "log-add-exp-exp",
      @egraph.PApp(Log, [
        @egraph.PApp(Add, [@egraph.PApp(Exp, [x]), @egraph.PApp(Exp, [y])]),
      ]),
      @egraph.PApp(LogSumExpPair, [x, y]),
    ),
    @egraph.Rewrite::new(
      "softplus-1-exp",
      @egraph.PApp(Log, [@egraph.PApp(Add, [one, @egraph.PApp(Exp, [x])])]),
      @egraph.PApp(Softplus, [x]),
    ),
    @egraph.Rewrite::new(
      "softplus-exp-1",
      @egraph.PApp(Log, [@egraph.PApp(Add, [@egraph.PApp(Exp, [x]), one])]),
      @egraph.PApp(Softplus, [x]),
    ),
    @egraph.Rewrite::new(
      "log1p-1-x",
      @egraph.PApp(Log, [@egraph.PApp(Add, [one, x])]),
      @egraph.PApp(Log1p, [x]),
    ),
    @egraph.Rewrite::new(
      "log1p-x-1",
      @egraph.PApp(Log, [@egraph.PApp(Add, [x, one])]),
      @egraph.PApp(Log1p, [x]),
    ),
    @egraph.Rewrite::new(
      "expm1-exp-1",
      @egraph.PApp(Sub, [@egraph.PApp(Exp, [x]), one]),
      @egraph.PApp(Expm1, [x]),
    ),
  ]
}

///|
fn expr_op_cost(op : ExprOp, children : ArrayView[Int64]) -> Int64 {
  let mut sum = 0L
  for c in children {
    sum = sum + c
  }
  let self_cost : Int64 = match op {
    InVar(_) | Const(_) => 1L
    LogSumExpAll | LogSumExpPair | Softplus | Log1p | Expm1 => 1L
    Neg | Add | Sub | Mul | Div | SumAll => 10L
    Exp | Log => 20L
  }
  sum + self_cost
}

///|
fn expr_op_to_meta(op : ExprOp) -> MetaPrim? {
  match op {
    Neg => Some(Unary(Neg))
    Exp => Some(Unary(Exp))
    Log => Some(Unary(Log))
    Add => Some(Binary(Add))
    Sub => Some(Binary(Sub))
    Mul => Some(Binary(Mul))
    Div => Some(Binary(Div))
    SumAll => Some(Reduce(Sum(None)))
    LogSumExpAll => Some(Reduce(LogSumExp(None)))
    LogSumExpPair => Some(Binary(LogSumExpPair))
    Softplus => Some(Unary(Softplus))
    Log1p => Some(Unary(Log1p))
    Expm1 => Some(Unary(Expm1))
    InVar(_) | Const(_) => None
  }
}

///|
fn eqn_to_expr_op(prim : MetaPrim) -> ExprOp? {
  match prim {
    Unary(Neg) => Some(Neg)
    Unary(Exp) => Some(Exp)
    Unary(Log) => Some(Log)
    Binary(Add) => Some(Add)
    Binary(Sub) => Some(Sub)
    Binary(Mul) => Some(Mul)
    Binary(Div) => Some(Div)
    Reduce(Sum(None)) => Some(SumAll)
    Reduce(LogSumExp(None)) => Some(LogSumExpAll)
    Binary(LogSumExpPair) => Some(LogSumExpPair)
    Unary(Softplus) => Some(Softplus)
    Unary(Log1p) => Some(Log1p)
    Unary(Expm1) => Some(Expm1)
    _ => None
  }
}

///|
/// Apply equality saturation over `moonstl/egraph` for algebraic simplification and numerical stabilization.
pub fn Jaxpr::optimize_egraph(
  self : Jaxpr,
  iter_limit~ : Int32 = 16,
  node_limit~ : Int32 = 2048,
) -> Jaxpr {
  // Only optimize pure single-output algebraic Jaxprs; pass through unsupported equations safely.
  if self.eqns.is_empty() {
    return self
  }
  let eg : @egraph.EGraph[ExprOp] = @egraph.EGraph::new()
  let var_class : Map[Int32, @egraph.EClassId] = Map([])
  let var_aval : Map[Int32, @spec.ShapedArray] = Map([])
  for v in self.invars {
    var_class[v.id] = eg.add(@egraph.ENode::leaf(InVar(v.id)))
    var_aval[v.id] = v.aval
  }
  let atom_class = fn(a : Atom) -> @egraph.EClassId? {
    match a {
      Var(v) => var_class.get(v.id)
      Lit(x, _) => Some(eg.add(@egraph.ENode::leaf(Const(f64_bits(x)))))
    }
  }
  for eqn in self.eqns {
    if eqn.outputs.length() != 1 {
      return self
    }
    match eqn_to_expr_op(eqn.prim) {
      None => return self
      Some(op) => {
        let ch : Array[@egraph.EClassId] = []
        for inp in eqn.inputs {
          match atom_class(inp) {
            Some(cid) => ch.push(cid)
            None => return self
          }
        }
        let cid = eg.add(@egraph.ENode::new(op, ch))
        let out_v = eqn.outputs[0]
        var_class[out_v.id] = cid
        var_aval[out_v.id] = out_v.aval
      }
    }
  }
  let _ = eg.saturate(stabilization_rewrites()[:], iter_limit~, node_limit~) catch {
    _ => false
  }
  let mut next_id = 0
  for v in self.invars {
    if v.id >= next_id {
      next_id = v.id + 1
    }
  }
  let new_eqns : Array[Eqn] = []
  let new_outs : Array[Var] = []
  let in_map : Map[Int32, Var] = Map([])
  for v in self.invars {
    in_map[v.id] = v
  }
  for ov in self.outvars {
    let cid = match var_class.get(ov.id) {
      Some(c) => c
      None => return self
    }
    let (_, expr) = eg.extract(cid, expr_op_cost)
    let nodes = expr.nodes()
    let atoms : Array[Atom] = []
    for n in nodes {
      match n.op {
        InVar(id) =>
          match in_map.get(id) {
            Some(iv) => atoms.push(Var(iv))
            None => return self
          }
        Const(b) => atoms.push(Lit(bits_f64(b), @spec.ShapedArray::new([])))
        other =>
          match expr_op_to_meta(other) {
            None => return self
            Some(mp) => {
              let in_atoms = n.children.map(fn(c) { atoms[c.value] })
              let aval = match mp {
                Reduce(LogSumExp(None)) | Reduce(Sum(None)) =>
                  @spec.ShapedArray::new([])
                Binary(LogSumExpPair) => {
                  let a0 = in_atoms[0].aval()
                  let a1 = in_atoms[1].aval()
                  a0.broadcast_with(a1) catch {
                    _ => a0
                  }
                }
                Binary(_) => {
                  let a0 = in_atoms[0].aval()
                  let a1 = in_atoms[1].aval()
                  a0.broadcast_with(a1) catch {
                    _ => a0
                  }
                }
                _ => in_atoms[0].aval()
              }
              let nv : Var = { id: next_id, aval, }
              next_id = next_id + 1
              new_eqns.push({ prim: mp, inputs: in_atoms, outputs: [nv], })
              atoms.push(Var(nv))
            }
          }
      }
    }
    match expr.root() {
      Some(rc) =>
        match atoms[rc.value] {
          Var(v) => new_outs.push(v)
          Lit(x, sh) => {
            let nv : Var = { id: next_id, aval: sh, }
            next_id = next_id + 1
            new_eqns.push({
              prim: Unary(StopGrad),
              inputs: [Lit(x, sh)],
              outputs: [nv],
            })
            new_outs.push(nv)
          }
        }
      None => return self
    }
  }
  Jaxpr::new(self.invars, new_eqns, new_outs)
}
