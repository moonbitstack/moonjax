// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// Returns the tile kernel specs lowered via `moontile` for the most recently traced `Jaxpr`.
pub fn CompiledFn::to_tile_plans(
  self : CompiledFn,
) -> Array[@ir.TilePlan] raise @spec.Refused {
  match self.last_jaxpr {
    Some(j) => @ir.lower_meta_tile(j)
    None => raise @spec.InvalidArgument("CompiledFn has not been traced yet")
  }
}
