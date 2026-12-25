// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Policy controlling behavior when a `CompiledFn` encounters an unseen signature.
#derive(Eq, @debug.Debug)
pub(all) enum OnRetrace {
  Allow
  Warn
  Refuse
}

///|
/// Input shape/dtype contract guarding `jit` against silent retracing (Paddle `InputSpec` / TF `input_signature`).
#derive(Eq, @debug.Debug)
pub(all) struct InputSpec {
  shapes : Array[@spec.SymShape]
}

///|
/// Creates an `InputSpec` from concrete static shapes and optional dtype.
pub fn InputSpec::from_static(
  shapes : Array[Array[Int32]],
  dtype~ : @spec.DType = @spec.F64,
) -> InputSpec {
  {
    shapes: shapes.map(fn(s) {
      { dims: s.map(fn(d) { @spec.Static(d) }), dtype, }
    }),
  }
}

///|
/// Validates concrete runtime arguments against this `InputSpec`.
pub fn InputSpec::validate(
  self : InputSpec,
  args : ArrayView[@spec.Tensor],
) -> Unit raise @spec.Refused {
  if args.length() != self.shapes.length() {
    raise @spec.InvalidArgument(
      "InputSpec expected \{self.shapes.length()} args, got \{args.length()}",
    )
  }
  for i = 0; i < args.length(); i = i + 1 {
    if !self.shapes[i].matches(args[i].shape()) {
      raise @spec.ShapeMismatch(
        "arg \{i} shape \{@debug.to_string(args[i].shape())} violates declared InputSpec",
      )
    }
  }
}

///|
/// Configuration bundle for `jit` compilation and retracing guards.
pub(all) struct JitConfig {
  donate_argnums : Array[Int32]
  on_retrace : OnRetrace
  input_spec : InputSpec?
  mesh : DeviceMesh
}

///|
/// Default `jit` configuration: no donated buffers, `Allow` retrace, single CPU mesh.
pub fn JitConfig::default() -> JitConfig {
  {
    donate_argnums: [],
    on_retrace: Allow,
    input_spec: None,
    mesh: DeviceMesh::single_cpu(),
  }
}

///|
/// Merge preset, `config`, and flat overrides via `@moonknob` three-tier
/// precedence (`Preset < Config < Flat`), settling conflicts with `clash`.
#callsite(autofill(loc))
pub fn JitConfig::resolve(
  config~ : JitConfig = JitConfig::default(),
  donate_argnums? : Array[Int32],
  on_retrace? : OnRetrace,
  input_spec? : InputSpec?,
  mesh? : DeviceMesh,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[JitConfig] = Ignore,
  loc~ : SourceLoc,
) -> JitConfig raise @spec.Refused {
  let merge = @moonknob.Merge::new(wins)
  let donate = merge.pick(
    "donate_argnums",
    config.donate_argnums,
    donate_argnums,
  )
  let retrace = merge.pick("on_retrace", config.on_retrace, on_retrace)
  let spec = merge.pick("input_spec", config.input_spec, input_spec)
  let resolved_mesh = match (wins, mesh) {
    (@moonknob.Extra, Some(m)) => m
    _ => config.mesh
  }
  for idx in donate {
    if idx < 0 {
      raise @spec.InvalidArgument(
        "JitConfig donate_argnums must be non-negative, got \{idx}",
      )
    }
  }
  let merged : JitConfig = {
    donate_argnums: donate,
    on_retrace: retrace,
    input_spec: spec,
    mesh: resolved_mesh,
  }
  merge.settle(clash, config, merged, "JitConfig::resolve", loc~)
}

///|
/// Compilation telemetry reported by `CompiledFn::stats`.
#derive(Eq, @debug.Debug)
pub(all) struct JitStats {
  compile_count : Int32
  cache_hits : Int32
  retrace_warnings : Int32
  used_ggml : Bool
}
