// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn ndarray_to_ggml_f32(
  nd : @moonvec.NDArray,
  name~ : String,
) -> @tensor.Tensor raise @spec.Refused {
  let ds = nd.to_doubles() catch { err => raise @spec.ShapeMismatch("\{err}") }
  let fs : Array[Float] = []
  for v in ds {
    fs.push(Float::from_double(v))
  }
  let sh = nd.shape()
  let ne : Array[Int32] = if sh.length() == 0 {
    [1]
  } else if sh.length() == 2 {
    [sh[1], sh[0]]
  } else {
    sh
  }
  @tensor.Tensor::from_f32(ne~, data=fs, name~) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn ggml_bytes_to_tensor(
  bytes : Bytes,
  shape : Array[Int32],
) -> @spec.Tensor raise @spec.Refused {
  let n = bytes.length() / 4
  let arr : FixedArray[Byte] = FixedArray::make(bytes.length(), b'\x00')
  for i = 0; i < bytes.length(); i = i + 1 {
    arr[i] = bytes[i]
  }
  let ds : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    ds.push(@tensor.read_f32_at(arr, i).to_double())
  }
  @spec.Tensor::from_array(ds, shape~)
}

///|
fn lower_jaxpr_to_ggml(
  jaxpr : @ir.Jaxpr,
  args : ArrayView[@spec.Tensor],
  donate_argnums : Array[Int32],
) -> (@graph.Graph, Array[@tensor.Tensor], Array[@spec.ShapedArray])? raise @spec.Refused {
  let ctx = @graph.Ctx::new()
  let env : Map[Int32, @tensor.Tensor] = Map([])
  for i = 0; i < jaxpr.invars.length(); i = i + 1 {
    let gt = ndarray_to_ggml_f32(args[i].to_ndarray(), name="in_\{i}")
    let mut node_t = ctx.input(gt) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    if donate_argnums.contains(i) {
      node_t = ctx.donate(node_t) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
    }
    env[jaxpr.invars[i].id] = node_t
  }
  let lit_as_tensor = fn(
    x : Double,
    sh : @spec.ShapedArray,
    target_shape : Array[Int32],
  ) -> @tensor.Tensor raise @spec.Refused {
    let ne = if sh.shape.length() == 0 { target_shape } else { sh.shape }
    let mut n = 1
    for d in ne {
      n = n * d
    }
    let data = Array::make(n, Float::from_double(x))
    let gt = @tensor.Tensor::from_f32(ne~, data~) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    ctx.input(gt) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
  }
  let read_atom = fn(
    a : @ir.Atom,
    target_ne : Array[Int32],
  ) -> @tensor.Tensor raise @spec.Refused {
    match a {
      @ir.Var(v) =>
        match env.get(v.id) {
          Some(t) => t
          None => raise @spec.TraceEscape("missing var v\{v.id}")
        }
      @ir.Lit(x, sh) => lit_as_tensor(x, sh, target_ne)
    }
  }
  for eqn in jaxpr.eqns {
    let mut target_ne : Array[Int32] = [1]
    for a in eqn.inputs {
      match a {
        @ir.Var(v) => {
          let t = env[v.id]
          if t.n_elements() > 1 {
            target_ne = t.ne()
          }
        }
        @ir.Lit(_, _) => ()
      }
    }
    let ins : Array[@tensor.Tensor] = []
    for a in eqn.inputs {
      ins.push(read_atom(a, target_ne))
    }
    let out_t : @tensor.Tensor? = match eqn.prim {
      @ir.Unary(@ir.Neg) =>
        Some(
          ctx.neg(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.Exp) =>
        Some(
          ctx.exp(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.Log) =>
        Some(
          ctx.log(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.Tanh) =>
        Some(
          ctx.tanh(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.Sqrt) =>
        Some(
          ctx.sqrt(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.Relu) =>
        Some(
          ctx.relu(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Unary(@ir.StopGrad) =>
        Some(
          ctx.cpy(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Binary(@ir.Add) =>
        Some(
          ctx.add(ins[0], ins[1]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Binary(@ir.Sub) =>
        Some(
          ctx.sub(ins[0], ins[1]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Binary(@ir.Mul) =>
        Some(
          ctx.mul(ins[0], ins[1]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Binary(@ir.Div) =>
        Some(
          ctx.div(ins[0], ins[1]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Reduce(@ir.Sum(None)) =>
        Some(
          ctx.sum(ins[0]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          },
        )
      @ir.Linalg(@ir.MatMul) =>
        if ins[0].ndim() == 2 && ins[1].ndim() == 2 {
          let bt = ctx.transpose(ins[1]) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          }
          let btc = ctx.cont(bt) catch {
            err => raise @spec.ShapeMismatch("\{err}")
          }
          Some(
            ctx.mul_mat(btc, ins[0]) catch {
              err => raise @spec.ShapeMismatch("\{err}")
            },
          )
        } else {
          None
        }
      _ => None
    }
    match out_t {
      Some(t) => env[eqn.outputs[0].id] = t
      None => return None
    }
  }
  let outs : Array[@tensor.Tensor] = []
  let out_avals : Array[@spec.ShapedArray] = []
  for ov in jaxpr.outvars {
    outs.push(ctx.output(env[ov.id]))
    out_avals.push(ov.aval)
  }
  Some((ctx.graph(), outs, out_avals))
}

///|
/// Compiled function caching `Jaxpr` traces by `(shape, dtype)` signature and lowering to `moonggml`.
pub struct CompiledFn {
  f : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused
  donate_argnums : Array[Int32]
  mesh : DeviceMesh
  on_retrace : OnRetrace
  input_spec : InputSpec?
  cache : Map[String, @ir.Jaxpr]
  mut compile_count : Int32
  mut cache_hits : Int32
  mut retrace_warnings : Int32
  mut last_used_ggml : Bool
  mut last_jaxpr : @ir.Jaxpr?
}

///|
/// Compiles a pure MoonBit tensor function into a cached `CompiledFn` with optional `InputSpec` guard.
pub fn jit(
  f : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused,
  donate_argnums~ : Array[Int32] = [],
  mesh~ : DeviceMesh = DeviceMesh::single_cpu(),
  on_retrace~ : OnRetrace = Allow,
  input_spec? : InputSpec,
) -> CompiledFn {
  {
    f,
    donate_argnums,
    mesh,
    on_retrace,
    input_spec,
    cache: Map([]),
    compile_count: 0,
    cache_hits: 0,
    retrace_warnings: 0,
    last_used_ggml: false,
    last_jaxpr: None,
  }
}

///|
/// Number of distinct `(shape, dtype)` compilations performed.
pub fn CompiledFn::compile_count(self : CompiledFn) -> Int32 {
  self.compile_count
}

///|
/// Whether the most recent invocation executed via `moonggml` graph arena.
pub fn CompiledFn::used_ggml(self : CompiledFn) -> Bool {
  self.last_used_ggml
}

///|
/// Returns full compilation telemetry snapshot.
pub fn CompiledFn::stats(self : CompiledFn) -> JitStats {
  {
    compile_count: self.compile_count,
    cache_hits: self.cache_hits,
    retrace_warnings: self.retrace_warnings,
    used_ggml: self.last_used_ggml,
  }
}

///|
/// Exports the most recently compiled `Jaxpr` as deterministic JSON for offline runtime handoff.
pub fn CompiledFn::to_ir_json(self : CompiledFn) -> String raise @spec.Refused {
  match self.last_jaxpr {
    Some(j) => j.to_json()
    None => raise @spec.InvalidArgument("CompiledFn has not been traced yet")
  }
}

///|
/// Lowers the most recently compiled `Jaxpr` directly into a standalone `moonggml.Graph`.
pub fn CompiledFn::to_ggml_graph(
  self : CompiledFn,
  example_args : ArrayView[@spec.Tensor],
) -> @graph.Graph? raise @spec.Refused {
  let jaxpr = match self.last_jaxpr {
    Some(j) => j
    None => {
      let _ = self.call(example_args)
      self.last_jaxpr.unwrap()
    }
  }
  match lower_jaxpr_to_ggml(jaxpr, example_args, self.donate_argnums) {
    Some((g, _, _)) => Some(g)
    None => None
  }
}

///|
fn sig_of(args : ArrayView[@spec.Tensor]) -> String {
  let parts : Array[String] = []
  for a in args {
    parts.push("\{@debug.to_string(a.shape())}:\{@debug.to_string(a.dtype())}")
  }
  parts.join("|")
}

///|
/// Executes the compiled function, enforcing `InputSpec` and `OnRetrace` guards.
pub fn CompiledFn::call(
  self : CompiledFn,
  args : ArrayView[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  match self.input_spec {
    Some(spec) => spec.validate(args)
    None => ()
  }
  let key = sig_of(args)
  let jaxpr = match self.cache.get(key) {
    Some(j) => {
      self.cache_hits = self.cache_hits + 1
      j
    }
    None => {
      if self.compile_count > 0 {
        match self.on_retrace {
          Refuse =>
            raise @spec.InvalidArgument(
              "jit retrace refused for new signature \{key} (already compiled \{self.compile_count} time(s))",
            )
          Warn => self.retrace_warnings = self.retrace_warnings + 1
          Allow => ()
        }
      }
      let avals : Array[@spec.ShapedArray] = []
      for a in args {
        avals.push(a.aval())
      }
      let traced = @trace.make_jaxpr(self.f, avals)
        .optimize_egraph()
        .cse()
        .dce()
      self.cache[key] = traced
      self.compile_count = self.compile_count + 1
      self.last_jaxpr = Some(traced)
      traced
    }
  }
  self.last_jaxpr = Some(jaxpr)
  match lower_jaxpr_to_ggml(jaxpr, args, self.donate_argnums) {
    Some((graph, out_ts, out_avals)) => {
      let sched = @sched.Sched::arena(backends=self.mesh.devices) catch {
        _ => return @ir.eval_jaxpr(jaxpr, args)
      }
      let passes = @plan.Passes::of(list=[@plan.rewrite, @plan.fuse])
      let _ = sched.run_with_passes(graph~, passes~) catch {
        _ => return @ir.eval_jaxpr(jaxpr, args)
      }
      let res : Array[@spec.Tensor] = []
      for i = 0; i < out_ts.length(); i = i + 1 {
        let raw = sched.read_back(out_ts[i]) catch {
          _ => {
            self.last_used_ggml = false
            return @ir.eval_jaxpr(jaxpr, args)
          }
        }
        res.push(ggml_bytes_to_tensor(raw, out_avals[i].shape))
      }
      self.last_used_ggml = true
      res
    }
    None => {
      self.last_used_ggml = false
      @ir.eval_jaxpr(jaxpr, args)
    }
  }
}

///|
/// Stateful Flax NNX JIT wrapper (`nnx.jit`): splits `VarRef` graph, runs cached compiled kernel
/// with buffer donation, and updates live references in place on exit.
pub struct CompiledStateFn {
  inner : CompiledFn
  def : @tree.GraphDef
  tags : Array[String]
}

///|
/// Wraps a pure state-transition function `Array[Tensor] -> Array[Tensor]` for stateful `VarRef` execution.
pub fn jit_state(
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
  step : (Array[@spec.Tensor]) -> Array[@spec.Tensor] raise @spec.Refused,
  donate~ : Bool = true,
) -> CompiledStateFn {
  let (def, state) = @tree.split(refs)
  let donate_argnums = if donate {
    Array::makei(state.values.length(), fn(i) { i })
  } else {
    []
  }
  { inner: jit(step, donate_argnums~), def, tags: state.tags, }
}

///|
/// Executes the compiled stateful step and updates all `VarRef` slots in place.
pub fn CompiledStateFn::call(
  self : CompiledStateFn,
  refs : Array[(String, @tree.VarRef[@spec.Tensor])],
) -> Unit raise @spec.Refused {
  let (_, state) = @tree.split(refs)
  let next_vals = self.inner.call(state.values[:])
  @tree.update(refs, { ids: state.ids, tags: self.tags, values: next_vals, })
}

///|
/// Number of distinct compilations performed by this stateful JIT wrapper.
pub fn CompiledStateFn::compile_count(self : CompiledStateFn) -> Int32 {
  self.inner.compile_count()
}
