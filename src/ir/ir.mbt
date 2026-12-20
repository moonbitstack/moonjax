///|
#derive(Eq, @debug.Debug)
pub(all) enum UnaryOp {
  Neg
  Exp
  Log
  Tanh
  Sin
  Cos
  Sqrt
  Abs
  Relu
  Sigmoid
  StopGrad
  Pow(Double)
  Softplus
  Log1p
  Expm1
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum BinaryOp {
  Add
  Sub
  Mul
  Div
  LogSumExpPair
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum ReindexOp {
  Reshape(Array[Int32])
  Transpose(Array[Int32])
  Broadcast(Array[Int32])
  Slice(start~ : Int32, end~ : Int32, axis~ : Int32)
  Concat(axis~ : Int32)
  Pad(before~ : Int32, after~ : Int32, axis~ : Int32, value~ : Double)
  Gather(indices~ : Array[Int32], axis~ : Int32)
  ScatterAdd(indices~ : Array[Int32], axis~ : Int32, target_dim~ : Int32)
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum ReduceOp {
  Sum(Int32?)
  Mean(Int32?)
  LogSumExp(Int32?)
  ReduceWindow(
    kind~ : @spec.WindowKind,
    window~ : Int32,
    stride~ : Int32,
    padding~ : Int32,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum LinalgOp {
  MatMul
  Solve
  Cholesky
  SolveTriangular(lower~ : Bool, trans~ : Bool)
  SvdValues
  Rfft
  Irfft(n~ : Int32)
  Conv1d(stride~ : Int32, padding~ : Int32, dilation~ : Int32, groups~ : Int32)
  Conv2d(
    stride_h~ : Int32,
    stride_w~ : Int32,
    pad_h~ : Int32,
    pad_w~ : Int32,
    dil_h~ : Int32,
    dil_w~ : Int32,
    groups~ : Int32,
  )
  Einsum(spec~ : String)
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum CollectiveOp {
  AllReduceSum
  AllGather
}

///|
/// Twelve-meta-primitive typed SSA differentiable intermediate representation.
#derive(Eq, @debug.Debug)
pub(all) enum MetaPrim {
  Unary(UnaryOp)
  Binary(BinaryOp)
  Select
  Cast(@spec.DType)
  Reindex(ReindexOp)
  Reduce(ReduceOp)
  DotGeneral(lhs_contract~ : Array[Int32], rhs_contract~ : Array[Int32])
  Linalg(LinalgOp)
  Cond(true_br~ : Jaxpr, false_br~ : Jaxpr)
  Scan(body~ : Jaxpr, length~ : Int32)
  CustomDiff(name~ : String)
  Collective(CollectiveOp)
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Var {
  id : Int32
  aval : @spec.ShapedArray
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum Atom {
  Var(Var)
  Lit(Double, @spec.ShapedArray)
}

///|
pub fn Atom::aval(self : Atom) -> @spec.ShapedArray {
  match self {
    Var(v) => v.aval
    Lit(_, a) => a
  }
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Eqn {
  prim : MetaPrim
  inputs : Array[Atom]
  outputs : Array[Var]
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Jaxpr {
  invars : Array[Var]
  eqns : Array[Eqn]
  outvars : Array[Var]
}

///|
pub fn Jaxpr::new(
  invars : Array[Var],
  eqns : Array[Eqn],
  outvars : Array[Var],
) -> Jaxpr {
  { invars, eqns, outvars, }
}

///|
pub fn prim_op_to_meta(op : @spec.PrimOp) -> MetaPrim {
  match op {
    Neg => Unary(Neg)
    Exp => Unary(Exp)
    Log => Unary(Log)
    Tanh => Unary(Tanh)
    Sin => Unary(Sin)
    Cos => Unary(Cos)
    Sqrt => Unary(Sqrt)
    Abs => Unary(Abs)
    Relu => Unary(Relu)
    Sigmoid => Unary(Sigmoid)
    StopGrad => Unary(StopGrad)
    Pow(p) => Unary(Pow(p))
    Add => Binary(Add)
    Sub => Binary(Sub)
    Mul => Binary(Mul)
    Div => Binary(Div)
    Select => Select
    Reshape(sh) => Reindex(Reshape(sh))
    Transpose(ax) => Reindex(Transpose(ax))
    Broadcast(sh) => Reindex(Broadcast(sh))
    Sum(ax) => Reduce(Sum(ax))
    Mean(ax) => Reduce(Mean(ax))
    MatMul => Linalg(MatMul)
    Cast(dt) => Cast(dt)
    Slice(start~, end~, axis~) => Reindex(Slice(start~, end~, axis~))
    Concat(axis~) => Reindex(Concat(axis~))
    Pad(before~, after~, axis~, value~) =>
      Reindex(Pad(before~, after~, axis~, value~))
    Gather(indices~, axis~) => Reindex(Gather(indices~, axis~))
    ScatterAdd(indices~, axis~, target_dim~) =>
      Reindex(ScatterAdd(indices~, axis~, target_dim~))
    Conv1d(stride~, padding~, dilation~, groups~) =>
      Linalg(Conv1d(stride~, padding~, dilation~, groups~))
    Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~) =>
      Linalg(
        Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~),
      )
    ReduceWindow(kind~, window~, stride~, padding~) =>
      Reduce(ReduceWindow(kind~, window~, stride~, padding~))
    Einsum(spec~) => Linalg(Einsum(spec~))
    LogSumExp(axis~) => Reduce(LogSumExp(axis))
    LogSumExpPair => Binary(LogSumExpPair)
    Softplus => Unary(Softplus)
    Log1p => Unary(Log1p)
    Expm1 => Unary(Expm1)
    Cholesky => Linalg(Cholesky)
    SolveTriangular(lower~, trans~) => Linalg(SolveTriangular(lower~, trans~))
    SvdValues => Linalg(SvdValues)
    Rfft => Linalg(Rfft)
    Irfft(n~) => Linalg(Irfft(n~))
    CustomVjp(id~) => CustomDiff(name="cvjp:\{id}")
    CustomJvp(id~) => CustomDiff(name="cjvp:\{id}")
    Custom(name) => CustomDiff(name~)
  }
}

///|
pub fn meta_to_prim_op(mp : MetaPrim) -> @spec.PrimOp raise @spec.Refused {
  match mp {
    Unary(Neg) => @spec.Neg
    Unary(Exp) => @spec.Exp
    Unary(Log) => @spec.Log
    Unary(Tanh) => @spec.Tanh
    Unary(Sin) => @spec.Sin
    Unary(Cos) => @spec.Cos
    Unary(Sqrt) => @spec.Sqrt
    Unary(Abs) => @spec.Abs
    Unary(Relu) => @spec.Relu
    Unary(Sigmoid) => @spec.Sigmoid
    Unary(StopGrad) => @spec.StopGrad
    Unary(Pow(p)) => @spec.Pow(p)
    Binary(Add) => @spec.Add
    Binary(Sub) => @spec.Sub
    Binary(Mul) => @spec.Mul
    Binary(Div) => @spec.Div
    Select => @spec.Select
    Reindex(Reshape(sh)) => @spec.Reshape(sh)
    Reindex(Transpose(ax)) => @spec.Transpose(ax)
    Reindex(Broadcast(sh)) => @spec.Broadcast(sh)
    Reduce(Sum(ax)) => @spec.Sum(ax)
    Reduce(Mean(ax)) => @spec.Mean(ax)
    Linalg(MatMul) => @spec.MatMul
    Unary(Softplus) => @spec.Softplus
    Unary(Log1p) => @spec.Log1p
    Unary(Expm1) => @spec.Expm1
    Binary(LogSumExpPair) => @spec.LogSumExpPair
    Cast(dt) => @spec.Cast(dt)
    Reindex(Slice(start~, end~, axis~)) => @spec.Slice(start~, end~, axis~)
    Reindex(Concat(axis~)) => @spec.Concat(axis~)
    Reindex(Pad(before~, after~, axis~, value~)) =>
      @spec.Pad(before~, after~, axis~, value~)
    Reindex(Gather(indices~, axis~)) => @spec.Gather(indices~, axis~)
    Reindex(ScatterAdd(indices~, axis~, target_dim~)) =>
      @spec.ScatterAdd(indices~, axis~, target_dim~)
    Reduce(LogSumExp(ax)) => @spec.LogSumExp(axis=ax)
    Reduce(ReduceWindow(kind~, window~, stride~, padding~)) =>
      @spec.ReduceWindow(kind~, window~, stride~, padding~)
    Linalg(Cholesky) => @spec.Cholesky
    Linalg(SolveTriangular(lower~, trans~)) =>
      @spec.SolveTriangular(lower~, trans~)
    Linalg(SvdValues) => @spec.SvdValues
    Linalg(Rfft) => @spec.Rfft
    Linalg(Irfft(n~)) => @spec.Irfft(n~)
    Linalg(Conv1d(stride~, padding~, dilation~, groups~)) =>
      @spec.Conv1d(stride~, padding~, dilation~, groups~)
    Linalg(
      Conv2d(stride_h~, stride_w~, pad_h~, pad_w~, dil_h~, dil_w~, groups~),
    ) =>
      @spec.Conv2d(
        stride_h~,
        stride_w~,
        pad_h~,
        pad_w~,
        dil_h~,
        dil_w~,
        groups~,
      )
    Linalg(Einsum(spec~)) => @spec.Einsum(spec~)
    CustomDiff(name~) => @spec.Custom(name)
    _ => raise @spec.UnsupportedPrimitive("meta primitive has no flat PrimOp")
  }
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
/// Evaluate a `Jaxpr` using `Tensor` operations (dispatches through active trace stack if traced).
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
