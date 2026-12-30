// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Pure `Pytree` SGD with optional momentum (`optax.sgd`).
pub struct Sgd {
  lr : Double
  momentum : Double
}

///|
/// Constructs an `Sgd` optimizer transform.
pub fn sgd(lr~ : Double, momentum~ : Double = 0.0) -> Sgd {
  { lr, momentum, }
}

///|
pub impl GradTransform for Sgd with fn init(_self, params) {
  let buf : Array[@spec.Tensor] = []
  for p in params {
    buf.push(@spec.Tensor::zeros(p.shape(), dtype=p.dtype()))
  }
  Buffers(buf)
}

///|
pub impl GradTransform for Sgd with fn update(self, grads, state, params?) {
  let _ = params
  let buf = match state {
    Buffers(b) => b
    _ => raise @spec.InvalidArgument("Sgd expects Buffers OptState")
  }
  let neg_lr = @spec.Tensor::scalar(-self.lr)
  let mu = @spec.Tensor::scalar(self.momentum)
  let next_buf : Array[@spec.Tensor] = []
  let updates : Array[@spec.Tensor] = []
  for i = 0; i < grads.length(); i = i + 1 {
    let v = if self.momentum == 0.0 { grads[i] } else { buf[i] * mu + grads[i] }
    next_buf.push(v)
    updates.push(v * neg_lr)
  }
  (updates, Buffers(next_buf))
}

///|
/// Pure `Pytree` Adam optimizer (`optax.adam`).
pub struct Adam {
  lr : Double
  b1 : Double
  b2 : Double
  eps : Double
}

///|
/// Constructs an `Adam` optimizer transform.
pub fn adam(
  lr~ : Double,
  b1~ : Double = 0.9,
  b2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
) -> Adam {
  { lr, b1, b2, eps, }
}

///|
pub impl GradTransform for Adam with fn init(_self, params) {
  let m : Array[@spec.Tensor] = []
  let v : Array[@spec.Tensor] = []
  for p in params {
    m.push(@spec.Tensor::zeros(p.shape(), dtype=p.dtype()))
    v.push(@spec.Tensor::zeros(p.shape(), dtype=p.dtype()))
  }
  Momentum(step=0, m~, v~)
}

///|
pub impl GradTransform for Adam with fn update(self, grads, state, params?) {
  let _ = params
  let (prev_step, m_prev, v_prev) = match state {
    Momentum(step~, m~, v~) => (step, m, v)
    _ => raise @spec.InvalidArgument("Adam expects Momentum OptState")
  }
  let step = prev_step + 1
  let bc1 = 1.0 - @math.pow(self.b1, step.to_double())
  let bc2 = 1.0 - @math.pow(self.b2, step.to_double())
  let b1 = @spec.Tensor::scalar(self.b1)
  let b2 = @spec.Tensor::scalar(self.b2)
  let ob1 = @spec.Tensor::scalar(1.0 - self.b1)
  let ob2 = @spec.Tensor::scalar(1.0 - self.b2)
  let eps = @spec.Tensor::scalar(self.eps)
  let neg_lr = @spec.Tensor::scalar(-self.lr)
  let s_bc1 = @spec.Tensor::scalar(bc1)
  let s_bc2 = @spec.Tensor::scalar(bc2)
  let m_next : Array[@spec.Tensor] = []
  let v_next : Array[@spec.Tensor] = []
  let updates : Array[@spec.Tensor] = []
  for i = 0; i < grads.length(); i = i + 1 {
    let g = grads[i]
    let m = m_prev[i] * b1 + g * ob1
    let v = v_prev[i] * b2 + g * g * ob2
    let m_hat = m / s_bc1
    let v_hat = v / s_bc2
    updates.push(neg_lr * m_hat / (v_hat.sqrt() + eps))
    m_next.push(m)
    v_next.push(v)
  }
  (updates, Momentum(step~, m=m_next, v=v_next))
}

///|
/// Pure `Pytree` AdamW optimizer with decoupled weight decay (`optax.adamw`).
pub fn adamw(
  lr~ : Double,
  weight_decay~ : Double = 0.01,
  b1~ : Double = 0.9,
  b2~ : Double = 0.999,
  eps~ : Double = 1.0e-8,
) -> Chain {
  chain([adam(lr~, b1~, b2~, eps~), add_decayed_weights(-lr * weight_decay)])
}

///|
/// Pure `Pytree` Lion sign-momentum optimizer (`optax.lion`).
pub struct Lion {
  lr : Double
  b1 : Double
  b2 : Double
}

///|
/// Constructs a `Lion` optimizer transform.
pub fn lion(lr~ : Double, b1~ : Double = 0.9, b2~ : Double = 0.99) -> Lion {
  { lr, b1, b2, }
}

///|
pub impl GradTransform for Lion with fn init(_self, params) {
  let m : Array[@spec.Tensor] = []
  for p in params {
    m.push(@spec.Tensor::zeros(p.shape(), dtype=p.dtype()))
  }
  Buffers(m)
}

///|
pub impl GradTransform for Lion with fn update(self, grads, state, params?) {
  let _ = params
  let m_prev = match state {
    Buffers(b) => b
    _ => raise @spec.InvalidArgument("Lion expects Buffers OptState")
  }
  let b1 = @spec.Tensor::scalar(self.b1)
  let ob1 = @spec.Tensor::scalar(1.0 - self.b1)
  let b2 = @spec.Tensor::scalar(self.b2)
  let ob2 = @spec.Tensor::scalar(1.0 - self.b2)
  let neg_lr = @spec.Tensor::scalar(-self.lr)
  let m_next : Array[@spec.Tensor] = []
  let updates : Array[@spec.Tensor] = []
  for i = 0; i < grads.length(); i = i + 1 {
    let g = grads[i]
    let upd = @spec.sign(m_prev[i] * b1 + g * ob1)
    updates.push(neg_lr * upd)
    m_next.push(m_prev[i] * b2 + g * ob2)
  }
  (updates, Buffers(m_next))
}
