// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for dynamic mixed-precision `GradScaler` resolved via `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct ScalerConfig {
  init_scale : Double
  growth_factor : Double
  backoff_factor : Double
  growth_interval : Int32
  min_scale : Double
  max_scale : Double
}

///|
/// Default `ScalerConfig` matching standard mixed-precision training defaults.
pub let default_scaler_config : ScalerConfig = {
  init_scale: 65536.0,
  growth_factor: 2.0,
  backoff_factor: 0.5,
  growth_interval: 2000,
  min_scale: 1.0,
  max_scale: 16777216.0,
}

///|
/// Resolves `ScalerConfig` using `@moonknob` precedence (`Preset < Config < Flat`).
pub fn ScalerConfig::resolve(
  config? : ScalerConfig,
  init_scale? : Double,
  growth_factor? : Double,
  backoff_factor? : Double,
  growth_interval? : Int32,
  min_scale? : Double,
  max_scale? : Double,
  wins~ : @moonknob.Wins = Extra,
) -> ScalerConfig {
  let base = config.unwrap_or(default_scaler_config)
  let merge = @moonknob.Merge::new(wins)
  {
    init_scale: merge.pick("init_scale", base.init_scale, init_scale),
    growth_factor: merge.pick(
      "growth_factor",
      base.growth_factor,
      growth_factor,
    ),
    backoff_factor: merge.pick(
      "backoff_factor",
      base.backoff_factor,
      backoff_factor,
    ),
    growth_interval: merge.pick(
      "growth_interval",
      base.growth_interval,
      growth_interval,
    ),
    min_scale: merge.pick("min_scale", base.min_scale, min_scale),
    max_scale: merge.pick("max_scale", base.max_scale, max_scale),
  }
}

///|
/// Immutable dynamic loss-scaling state.
#derive(Eq, @debug.Debug)
pub(all) struct ScalerState {
  scale : Double
  good_steps : Int32
}

///|
/// Pure-functional dynamic loss scaler for `Bf16`/`F16`/`FP8`/OCP `MX` mixed-precision training.
pub struct GradScaler {
  config : ScalerConfig
}

///|
/// Constructs a `GradScaler` from optional `ScalerConfig`.
pub fn GradScaler::new(
  config~ : ScalerConfig = default_scaler_config,
) -> GradScaler {
  { config, }
}

///|
/// Returns the initial `ScalerState`.
pub fn GradScaler::init(self : GradScaler) -> ScalerState {
  { scale: self.config.init_scale, good_steps: 0, }
}

///|
/// Scales a scalar loss tensor before calling backward.
pub fn GradScaler::scale_loss(
  _self : GradScaler,
  state : ScalerState,
  loss : @spec.Tensor,
) -> @spec.Tensor {
  loss * @spec.Tensor::scalar(state.scale)
}

///|
/// Unscales a `Pytree` of gradients by `1 / state.scale`.
pub fn[P : @spec.Pytree] GradScaler::unscale_grads(
  _self : GradScaler,
  state : ScalerState,
  grads : P,
) -> P raise @spec.Refused {
  let inv = @spec.Tensor::scalar(1.0 / state.scale)
  @spec.tree_map(g => g * inv, grads)
}

///|
/// Returns true iff every leaf tensor in `tree` contains only finite (non-NaN, non-Inf) values.
pub fn[P : @spec.Pytree] all_finite(tree : P) -> Bool raise @spec.Refused {
  let leaves = @spec.tree_leaves(tree)
  for leaf in leaves {
    let ds = leaf.to_doubles()
    for v in ds {
      if v.is_nan() || v.is_inf() {
        return false
      }
    }
  }
  true
}

///|
/// Conditionally commits `updates` to `params`: if any gradient leaf is non-finite (`Inf`/`NaN`),
/// skips the parameter update entirely and shrinks `scale` by `backoff_factor`.
/// After `growth_interval` consecutive finite steps, grows `scale` by `growth_factor`.
pub fn[P : @spec.Pytree] GradScaler::step_updates(
  self : GradScaler,
  state : ScalerState,
  params : P,
  grads : P,
  updates : P,
) -> (P, ScalerState, Bool) raise @spec.Refused {
  if !all_finite(grads) {
    let next_s = state.scale * self.config.backoff_factor
    let clamped = if next_s < self.config.min_scale {
      self.config.min_scale
    } else {
      next_s
    }
    return (params, { scale: clamped, good_steps: 0, }, false)
  }
  let next_params = apply_updates(params, updates)
  let next_good = state.good_steps + 1
  if next_good >= self.config.growth_interval {
    let grown = state.scale * self.config.growth_factor
    let clamped = if grown > self.config.max_scale {
      self.config.max_scale
    } else {
      grown
    }
    (next_params, { scale: clamped, good_steps: 0, }, true)
  } else {
    (next_params, { scale: state.scale, good_steps: next_good, }, true)
  }
}
