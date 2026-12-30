// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Immutable state bag carried by composable `GradTransform` instances.
pub(all) enum OptState {
  Empty
  Step(Int32)
  Buffers(Array[@spec.Tensor])
  Momentum(step~ : Int32, m~ : Array[@spec.Tensor], v~ : Array[@spec.Tensor])
  Chain(Array[OptState])
}

///|
/// Open Optax-style pure `Pytree` gradient transformation contract.
/// Downstream optimizers (`moondl/opt`, PDE/control solvers) implement this trait directly.
pub(open) trait GradTransform {
  fn init(Self, ArrayView[@spec.Tensor]) -> OptState raise @spec.Refused
  fn update(
    Self,
    ArrayView[@spec.Tensor],
    OptState,
    params? : ArrayView[@spec.Tensor],
  ) -> (Array[@spec.Tensor], OptState) raise @spec.Refused
}

///|
/// Applies gradient update leaves `updates` to parameter `Pytree` `params`: `p + u`.
pub fn[P : @spec.Pytree] apply_updates(
  params : P,
  updates : P,
) -> P raise @spec.Refused {
  let (ps, def) = P::flatten(params)
  let (us, _) = P::flatten(updates)
  if ps.length() != us.length() {
    raise @spec.InvalidArgument("apply_updates leaf count mismatch")
  }
  let next : Array[@spec.Tensor] = []
  for i = 0; i < ps.length(); i = i + 1 {
    next.push(ps[i] + us[i])
  }
  P::unflatten(def, next[:])
}

///|
/// Runs a `GradTransform` across arbitrary `Pytree` gradients and optional parameters.
pub fn[P : @spec.Pytree, T : GradTransform] update_pytree(
  tx : T,
  grads : P,
  state : OptState,
  params? : P,
) -> (P, OptState) raise @spec.Refused {
  let (gs, def) = P::flatten(grads)
  let (us, next_state) = match params {
    Some(p) => {
      let (ps, _) = P::flatten(p)
      tx.update(gs[:], state, params=ps[:])
    }
    None => tx.update(gs[:], state)
  }
  (P::unflatten(def, us[:]), next_state)
}

///|
/// Composes a sequence of `GradTransform` stages into a single pipeline (`optax.chain`).
pub struct Chain {
  steps : Array[&GradTransform]
}

///|
/// Creates a composed `Chain` transform executing `steps` in order.
pub fn chain(steps : Array[&GradTransform]) -> Chain {
  { steps, }
}

///|
pub impl GradTransform for Chain with fn init(self, params) {
  let states : Array[OptState] = []
  for s in self.steps {
    states.push(s.init(params))
  }
  Chain(states)
}

///|
pub impl GradTransform for Chain with fn update(self, grads, state, params?) {
  let states = match state {
    Chain(ss) => ss
    _ => raise @spec.InvalidArgument("Chain expects Chain OptState")
  }
  let mut cur = grads.to_owned()
  let next_states : Array[OptState] = []
  for i = 0; i < self.steps.length(); i = i + 1 {
    let (u, ns) = match params {
      Some(p) => self.steps[i].update(cur[:], states[i], params=p)
      None => self.steps[i].update(cur[:], states[i])
    }
    cur = u
    next_states.push(ns)
  }
  (cur, Chain(next_states))
}

///|
/// Stateless constant scaling transform (`optax.scale`).
pub struct Scale {
  factor : Double
}

///|
/// Constructs a `Scale` transform multiplying every gradient leaf by `factor`.
pub fn scale(factor : Double) -> Scale {
  { factor, }
}

///|
pub impl GradTransform for Scale with fn init(_self, _params) {
  Empty
}

///|
pub impl GradTransform for Scale with fn update(self, grads, state, params?) {
  let _ = params
  let f = @spec.Tensor::scalar(self.factor)
  let out : Array[@spec.Tensor] = []
  for g in grads {
    out.push(g * f)
  }
  (out, state)
}

///|
/// Decoupled weight decay transform (`optax.add_decayed_weights`).
pub struct WeightDecay {
  decay : Double
}

///|
/// Constructs a `WeightDecay` transform adding `decay * param` to each gradient leaf.
pub fn add_decayed_weights(decay : Double) -> WeightDecay {
  { decay, }
}

///|
pub impl GradTransform for WeightDecay with fn init(_self, _params) {
  Empty
}

///|
pub impl GradTransform for WeightDecay with fn update(
  self,
  grads,
  state,
  params?,
) {
  match params {
    None => (grads.to_owned(), state)
    Some(ps) => {
      let d = @spec.Tensor::scalar(self.decay)
      let out : Array[@spec.Tensor] = []
      for i = 0; i < grads.length(); i = i + 1 {
        out.push(grads[i] + ps[i] * d)
      }
      (out, state)
    }
  }
}

///|
/// Global L2 norm gradient clipping (`optax.clip_by_global_norm`).
pub struct ClipNorm {
  max_norm : Double
}

///|
/// Constructs a `ClipNorm` transform rescaling gradients when global L2 norm exceeds `max_norm`.
pub fn clip_by_global_norm(max_norm : Double) -> ClipNorm {
  { max_norm, }
}

///|
pub impl GradTransform for ClipNorm with fn init(_self, _params) {
  Empty
}

///|
pub impl GradTransform for ClipNorm with fn update(self, grads, state, params?) {
  let _ = params
  let mut sq = 0.0
  for g in grads {
    let ds = g.to_doubles()
    for v in ds {
      sq = sq + v * v
    }
  }
  let norm = @math.pow(sq, 0.5)
  if norm <= self.max_norm || norm == 0.0 {
    return (grads.to_owned(), state)
  }
  let s = @spec.Tensor::scalar(self.max_norm / norm)
  let out : Array[@spec.Tensor] = []
  for g in grads {
    out.push(g * s)
  }
  (out, state)
}
