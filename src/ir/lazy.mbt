// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for Jittor-style lazy fusion scopes resolved via `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct FusionConfig {
  max_ops : Int32
  enable_egraph : Bool
  tile_block : Int32
}

///|
/// Default `FusionConfig`.
pub let default_fusion_config : FusionConfig = {
  max_ops: 128,
  enable_egraph: true,
  tile_block: 128,
}

///|
/// Resolves `FusionConfig` using `@moonknob` precedence (`Preset < Config < Flat`).
pub fn FusionConfig::resolve(
  config? : FusionConfig,
  max_ops? : Int32,
  enable_egraph? : Bool,
  tile_block? : Int32,
  wins~ : @moonknob.Wins = Extra,
) -> FusionConfig {
  let base = config.unwrap_or(default_fusion_config)
  let merge = @moonknob.Merge::new(wins)
  {
    max_ops: merge.pick("max_ops", base.max_ops, max_ops),
    enable_egraph: merge.pick(
      "enable_egraph",
      base.enable_egraph,
      enable_egraph,
    ),
    tile_block: merge.pick("tile_block", base.tile_block, tile_block),
  }
}

///|
/// Deferred meta-operator node queued inside a `LazyGraph` fusion scope.
pub struct LazyNode {
  id : Int32
  op : MetaPrim
  inputs : Array[Int32]
  aval : @spec.ShapedArray
}

///|
/// Jittor-style lazy evaluation DAG that buffers consecutive meta-operators and fuses them
/// into a single `Jaxpr` + `@kernel.KernelSpec` batch on materialization.
pub struct LazyGraph {
  config : FusionConfig
  nodes : Array[LazyNode]
  inputs : Array[@spec.Tensor]
  mut temp_allocs_avoided : Int32
}

///|
/// Creates an empty `LazyGraph` with optional `FusionConfig`.
pub fn LazyGraph::new(
  config~ : FusionConfig = default_fusion_config,
) -> LazyGraph {
  { config, nodes: [], inputs: [], temp_allocs_avoided: 0, }
}

///|
/// Registers an eager input tensor and returns its graph node ID.
pub fn LazyGraph::input(self : LazyGraph, t : @spec.Tensor) -> Int32 {
  let id = self.nodes.length()
  let input_idx = self.inputs.length()
  self.inputs.push(t)
  self.nodes.push({
    id,
    op: Unary(StopGrad),
    inputs: [-(input_idx + 1)],
    aval: t.aval(),
  })
  id
}

///|
/// Appends a deferred meta-operator node to the graph without materializing intermediate buffers.
pub fn LazyGraph::emit(
  self : LazyGraph,
  op : MetaPrim,
  inputs : Array[Int32],
  aval : @spec.ShapedArray,
) -> Int32 {
  let id = self.nodes.length()
  self.nodes.push({ id, op, inputs, aval, })
  if self.nodes.length() > self.inputs.length() + 1 {
    self.temp_allocs_avoided = self.temp_allocs_avoided + 1
  }
  id
}

///|
/// Compiles the deferred `LazyGraph` into an optimized `Jaxpr` targeting `output_ids`.
pub fn LazyGraph::to_jaxpr(
  self : LazyGraph,
  output_ids : ArrayView[Int32],
) -> Jaxpr {
  let invars : Array[Var] = []
  let var_of_node : Map[Int32, Var] = Map([])
  let eqns : Array[Eqn] = []
  let mut next_vid = 0
  for n in self.nodes {
    if !n.inputs.is_empty() && n.inputs[0] < 0 {
      let v : Var = { id: next_vid, aval: n.aval, }
      next_vid = next_vid + 1
      invars.push(v)
      var_of_node[n.id] = v
    } else {
      let in_atoms : Array[Atom] = []
      for iid in n.inputs {
        match var_of_node.get(iid) {
          Some(v) => in_atoms.push(Var(v))
          None => ()
        }
      }
      let ov : Var = { id: next_vid, aval: n.aval, }
      next_vid = next_vid + 1
      eqns.push({ prim: n.op, inputs: in_atoms, outputs: [ov], })
      var_of_node[n.id] = ov
    }
  }
  let outvars : Array[Var] = []
  for oid in output_ids {
    match var_of_node.get(oid) {
      Some(v) => outvars.push(v)
      None => ()
    }
  }
  let jp = Jaxpr::new(invars, eqns, outvars)
  if self.config.enable_egraph {
    jp.optimize_egraph().cse().dce()
  } else {
    jp.cse().dce()
  }
}

///|
/// Materializes the deferred graph outputs by fusing into a `Jaxpr` and evaluating once.
pub fn LazyGraph::materialize(
  self : LazyGraph,
  output_ids : ArrayView[Int32],
) -> (Array[@spec.Tensor], Array[@kernel.KernelSpec]) raise @spec.Refused {
  let jp = self.to_jaxpr(output_ids)
  let kernels = lower_meta_kernels(jp, block=self.config.tile_block)
  let outs = eval_jaxpr(jp, self.inputs[:])
  (outs, kernels)
}

///|
let lazy_depth : Ref[Int32] = { val: 0, }

///|
/// Returns true when executing inside an active `with_lazy_fusion` lexical scope.
pub fn is_lazy_fusion() -> Bool {
  lazy_depth.val > 0
}

///|
/// Lexical RAII scope enabling Jittor-style lazy meta-operator fusion.
pub fn[T] with_lazy_fusion(
  f : (LazyGraph) -> T raise @spec.Refused,
  config~ : FusionConfig = default_fusion_config,
) -> T raise @spec.Refused {
  let g = LazyGraph::new(config~)
  lazy_depth.val = lazy_depth.val + 1
  defer {
    lazy_depth.val = lazy_depth.val - 1
  }
  f(g)
}
