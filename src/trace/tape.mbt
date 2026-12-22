// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Recorded primitive node on a reverse-mode `VjpTrace` tape.
pub struct TapeEntry {
  op : @spec.PrimOp
  inputs : Array[@spec.Tensor]
  output : @spec.Tensor
  out_id : Int32
  in_ids : Array[Int32?]
}

///|
/// Reverse-mode tracing handler recording `TapeEntry` nodes for adjoint replay.
pub struct VjpTrace {
  lv : Int32
  mut next_id : Int32
  values : Map[Int32, @spec.Tensor]
  entries : Array[TapeEntry]
  vjp_residuals : Map[Int32, Array[@spec.Tensor]]
}

///|
fn VjpTrace::box_val(self : VjpTrace, val : @spec.Tensor) -> @spec.Tensor {
  let id = self.next_id
  self.next_id = self.next_id + 1
  self.values[id] = val
  @spec.Traced({ id, level: self.lv, aval: val.aval(), })
}

///|
fn VjpTrace::unbox(
  self : VjpTrace,
  t : @spec.Tensor,
) -> (@spec.Tensor, Int32?) raise @spec.Refused {
  match t {
    Traced(h) if h.level == self.lv =>
      match self.values.get(h.id) {
        Some(v) => (v, Some(h.id))
        None => raise @spec.TraceEscape("missing vjp value \{h.id}")
      }
    other => (other, None)
  }
}

///|
impl @spec.TraceHandler for VjpTrace with fn level(self) {
  self.lv
}

///|
impl @spec.TraceHandler for VjpTrace with fn apply_prim(self, op, args) {
  let vals : Array[@spec.Tensor] = []
  let ids : Array[Int32?] = []
  for a in args {
    let (v, id) = self.unbox(a)
    vals.push(v)
    ids.push(id)
  }
  let (out_val, res_opt) = match op {
    @spec.CustomVjp(id~) => {
      let entry = @spec.lookup_custom_vjp(id)
      let (ov, res) = (entry.fwd)(vals)
      (ov, Some(res))
    }
    _ => (@spec.dispatch_prim(op, vals), None)
  }
  let boxed = self.box_val(out_val)
  let out_id = match boxed {
    Traced(h) => h.id
    _ => -1
  }
  match res_opt {
    Some(r) => self.vjp_residuals[out_id] = r
    None => ()
  }
  self.entries.push({ op, inputs: vals, output: out_val, out_id, in_ids: ids, })
  boxed
}

///|
fn VjpTrace::backward_pass(
  self : VjpTrace,
  out_id : Int32?,
  cotangent : @spec.Tensor,
  in_ids : Array[Int32],
) -> Array[@spec.Tensor] raise @spec.Refused {
  let grads : Map[Int32, @spec.Tensor] = Map([])
  match out_id {
    Some(oid) => grads[oid] = cotangent
    None => ()
  }
  let mut i = self.entries.length() - 1
  while i >= 0 {
    let e = self.entries[i]
    match grads.get(e.out_id) {
      Some(g_out) => {
        let in_grads = match e.op {
          @spec.CustomVjp(id~) => {
            let entry = @spec.lookup_custom_vjp(id)
            let res = self.vjp_residuals.get(e.out_id).unwrap_or([])
            (entry.bwd)(res, g_out)
          }
          _ => vjp_prim(e.op, e.inputs, e.output, g_out)
        }
        for j = 0; j < e.in_ids.length(); j = j + 1 {
          match e.in_ids[j] {
            Some(iid) => {
              let cur = match grads.get(iid) {
                Some(prev) => prev + in_grads[j]
                None => in_grads[j]
              }
              grads[iid] = cur
            }
            None => ()
          }
        }
      }
      None => ()
    }
    i = i - 1
  }
  let res : Array[@spec.Tensor] = []
  for id in in_ids {
    match grads.get(id) {
      Some(g) => res.push(g)
      None => res.push(same_shape_zeros(self.values[id]))
    }
  }
  res
}

///|
let no_grad_depth : Ref[Int32] = { val: 0, }

///|
/// Returns `true` when executing inside a `no_grad` or `infer_mode` lexical guard.
pub fn is_no_grad() -> Bool {
  no_grad_depth.val > 0
}

///|
/// Lexical RAII guard disabling gradient recording inside `body` (`torch.no_grad`).
pub fn[R] no_grad(body : () -> R raise @spec.Refused) -> R raise @spec.Refused {
  no_grad_depth.val = no_grad_depth.val + 1
  defer {
    no_grad_depth.val = no_grad_depth.val - 1
  }
  body()
}

///|
/// Lexical RAII inference-mode guard (`torch.inference_mode`).
pub fn[R] infer_mode(
  body : () -> R raise @spec.Refused,
) -> R raise @spec.Refused {
  no_grad(body)
}

///|
/// Imperative dynamic-control-flow reverse-mode `Tape` (`loss.backward()`).
pub struct Tape {
  trace : VjpTrace
  persistent : Bool
  create_graph : Bool
  mut closed : Bool
}

///|
/// Creates and activates a new reverse-mode `Tape` on the dynamic trace stack.
pub fn Tape::new(
  persistent~ : Bool = false,
  create_graph~ : Bool = false,
) -> Tape {
  let lv = @spec.current_level() + 1
  let trace : VjpTrace = {
    lv,
    next_id: 0,
    values: Map([]),
    entries: [],
    vjp_residuals: Map([]),
  }
  if !is_no_grad() {
    @spec.push_handler(trace)
  }
  { trace, persistent, create_graph, closed: false, }
}

///|
/// Registers `x` as a differentiated variable watched by this `Tape`.
pub fn Tape::watch(self : Tape, x : @spec.Tensor) -> @spec.Tensor {
  if is_no_grad() {
    x
  } else {
    self.trace.box_val(x)
  }
}

///|
fn Tape::close(self : Tape) -> Unit {
  if !self.closed {
    self.closed = true
    if !is_no_grad() {
      @spec.pop_handler()
    }
  }
}

///|
/// Computes reverse-mode gradients of scalar `loss` with respect to `targets`.
pub fn Tape::backward(
  self : Tape,
  loss : @spec.Tensor,
  targets : Array[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  let (lv, lid) = self.trace.unbox(loss)
  let ids : Array[Int32] = []
  for t in targets {
    match t {
      Traced(h) if h.level == self.trace.lv => ids.push(h.id)
      _ => raise @spec.TraceEscape("target tensor was not watched on Tape")
    }
  }
  if !self.persistent {
    self.close()
  }
  self.trace.backward_pass(lid, same_shape_ones(lv), ids)
}

///|
/// Computes dense Jacobian matrix `[m, n]` of `output` with respect to watched `target`.
pub fn Tape::jacobian(
  self : Tape,
  output : @spec.Tensor,
  target : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let (ov, oid) = self.trace.unbox(output)
  let tid = match target {
    Traced(h) if h.level == self.trace.lv => h.id
    _ => raise @spec.TraceEscape("target tensor was not watched on Tape")
  }
  let m = ov.size()
  let n = self.trace.values[tid].size()
  let out = Array::make(m * n, 0.0)
  for r = 0; r < m; r = r + 1 {
    let e = Array::make(m, 0.0)
    e[r] = 1.0
    let er = @spec.Tensor::from_array(e, shape=ov.shape())
    let row = self.trace.backward_pass(oid, er, [tid])[0].to_doubles()
    for c = 0; c < n; c = c + 1 {
      out[r * n + c] = row[c]
    }
  }
  if !self.persistent {
    self.close()
  }
  @spec.Tensor::from_array(out, shape=[m, n])
}

///|
/// Computes batched per-sample Jacobian `[B, m, n]` along leading axis 0.
pub fn Tape::batch_jacobian(
  self : Tape,
  output : @spec.Tensor,
  target : @spec.Tensor,
) -> @spec.Tensor raise @spec.Refused {
  let (ov, oid) = self.trace.unbox(output)
  let tid = match target {
    Traced(h) if h.level == self.trace.lv => h.id
    _ => raise @spec.TraceEscape("target tensor was not watched on Tape")
  }
  let osh = ov.shape()
  let tsh = self.trace.values[tid].shape()
  let b = osh[0]
  let m = ov.size() / b
  let n = self.trace.values[tid].size() / b
  let out = Array::make(b * m * n, 0.0)
  for bi = 0; bi < b; bi = bi + 1 {
    for r = 0; r < m; r = r + 1 {
      let e = Array::make(ov.size(), 0.0)
      e[bi * m + r] = 1.0
      let er = @spec.Tensor::from_array(e, shape=osh)
      let g = self.trace.backward_pass(oid, er, [tid])[0].to_doubles()
      for c = 0; c < n; c = c + 1 {
        out[(bi * m + r) * n + c] = g[bi * n + c]
      }
    }
  }
  if !self.persistent {
    self.close()
  }
  let _ = tsh
  @spec.Tensor::from_array(out, shape=[b, m, n])
}

///|
/// Executes `body` with a lexically scoped RAII `Tape`, guaranteeing stack pop on exit or error.
pub fn[R] with_tape(
  persistent~ : Bool = false,
  create_graph~ : Bool = false,
  body : (Tape) -> R raise @spec.Refused,
) -> R raise @spec.Refused {
  let tape = Tape::new(persistent~, create_graph~)
  defer tape.close()
  body(tape)
}
