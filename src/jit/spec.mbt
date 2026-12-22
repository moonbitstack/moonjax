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
/// Compilation telemetry reported by `CompiledFn::stats`.
#derive(Eq, @debug.Debug)
pub(all) struct JitStats {
  compile_count : Int32
  cache_hits : Int32
  retrace_warnings : Int32
  used_ggml : Bool
}
