// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Elementwise unary meta-primitive opcodes.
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
/// Elementwise binary meta-primitive opcodes.
#derive(Eq, @debug.Debug)
pub(all) enum BinaryOp {
  Add
  Sub
  Mul
  Div
  LogSumExpPair
}

///|
/// Spatial reindexing and layout meta-primitive opcodes.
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
/// Reduction meta-primitive opcodes.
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
/// Linear algebra, convolution, and spectral meta-primitive opcodes.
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
/// Distributed collective communication opcodes for `shard_map`.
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
/// Lowers a flat `@spec.PrimOp` into the canonical `MetaPrim` IR opcode.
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
/// Converts a `MetaPrim` back to a flat `@spec.PrimOp` when representable.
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
/// Fused tile kernel descriptor produced from `MetaPrim` chains (Jittor / moontile bridge).
#derive(Eq, @debug.Debug)
pub(all) struct TilePlan {
  kind : String
  ops : Array[String]
  fused_count : Int32
}

///|
/// Groups consecutive fusable `Unary`/`Binary`/`Reindex`/`Reduce` equations into `TilePlan` kernels.
pub fn lower_meta_tile(jaxpr : Jaxpr) -> Array[TilePlan] {
  let plans : Array[TilePlan] = []
  let mut cur : Array[String] = []
  let flush = fn(kind : String) {
    if !cur.is_empty() {
      plans.push({ kind, ops: cur.copy(), fused_count: cur.length(), })
      cur = []
    }
  }
  for eqn in jaxpr.eqns {
    match eqn.prim {
      Unary(u) => cur.push("unary:\{@debug.to_string(u)}")
      Binary(b) => cur.push("binary:\{@debug.to_string(b)}")
      Select => cur.push("select")
      Cast(dt) => cur.push("cast:\{@debug.to_string(dt)}")
      Reindex(_) => {
        cur.push("reindex")
        flush("reindex_fused")
      }
      Reduce(_) => {
        cur.push("reduce")
        flush("reindex_reduce_fused")
      }
      Linalg(Conv1d(..)) | Linalg(Conv2d(..)) => {
        flush("elementwise_fused")
        plans.push({ kind: "conv_tile", ops: ["conv"], fused_count: 1, })
      }
      other => {
        flush("elementwise_fused")
        plans.push({
          kind: "op",
          ops: [@debug.to_string(other)],
          fused_count: 1,
        })
      }
    }
  }
  flush("elementwise_fused")
  plans
}

///|
/// Lowers a `Jaxpr` into real executable `@kernel.KernelSpec` descriptors targeting `moontile`
/// CPU SIMD / WebGPU backends.
pub fn lower_meta_kernels(
  jaxpr : Jaxpr,
  block~ : Int32 = 128,
) -> Array[@kernel.KernelSpec] {
  let specs : Array[@kernel.KernelSpec] = []
  let mut idx = 0
  for eqn in jaxpr.eqns {
    let n = if eqn.outputs.is_empty() {
      1
    } else {
      let s = eqn.outputs[0].aval.size()
      if s > 0 {
        s
      } else {
        1
      }
    }
    let name = "mjx_k\{idx}"
    idx = idx + 1
    match eqn.prim {
      Unary(Relu) =>
        specs.push(@kernel.elementwise_spec(name, @kernel.Relu, n, block~))
      Binary(Add) =>
        specs.push(@kernel.elementwise_spec(name, @kernel.Add, n, block~))
      Binary(Sub) =>
        specs.push(@kernel.elementwise_spec(name, @kernel.Sub, n, block~))
      Binary(Mul) =>
        specs.push(@kernel.elementwise_spec(name, @kernel.Mul, n, block~))
      Binary(Div) =>
        specs.push(@kernel.elementwise_spec(name, @kernel.Div, n, block~))
      Linalg(MatMul) => {
        let a_sh = eqn.inputs[0].aval().shape
        let b_sh = eqn.inputs[1].aval().shape
        if a_sh.length() == 2 && b_sh.length() == 2 {
          specs.push(@kernel.gemm_spec(name, m=a_sh[0], n=b_sh[1], k=a_sh[1]))
        }
      }
      Linalg(Conv2d(stride_h~, pad_h~, ..)) => {
        let x_sh = eqn.inputs[0].aval().shape
        let w_sh = eqn.inputs[1].aval().shape
        if x_sh.length() == 4 && w_sh.length() == 4 {
          specs.push(
            @kernel.conv2d_spec(
              name,
              h=x_sh[2],
              w=x_sh[3],
              kh=w_sh[2],
              kw=w_sh[3],
              stride=stride_h,
              pad=pad_h,
            ),
          )
        }
      }
      _ => ()
    }
  }
  specs
}
