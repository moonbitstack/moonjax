// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Single-axis sharding descriptor.
pub(all) enum Sharding {
  Replicated
  Sharded(Int32)
}

///|
/// Named multi-axis GSPMD partition specification (`jax.sharding.PartitionSpec`).
#derive(Eq, @debug.Debug)
pub(all) struct PartSpec {
  axes : Array[String?]
}

///|
/// Creates a `PartSpec` from optional mesh axis names per tensor dimension.
pub fn PartSpec::new(axes : Array[String?]) -> PartSpec {
  { axes, }
}

///|
/// Replicated partition specification across all axes.
pub fn PartSpec::replicated() -> PartSpec {
  { axes: [], }
}

///|
/// Pairs a logical multi-axis `DeviceMesh` with a `PartSpec` (`jax.sharding.NamedSharding`).
pub struct NamedSharding {
  mesh : DeviceMesh
  spec : PartSpec
}

///|
/// Constructs a `NamedSharding` descriptor over `mesh` and `spec`.
pub fn NamedSharding::new(mesh : DeviceMesh, spec : PartSpec) -> NamedSharding {
  { mesh, spec, }
}

///|
/// Returns the logical shard count implied by a `NamedSharding` mesh.
pub fn NamedSharding::world_size(self : NamedSharding) -> Int32 {
  self.mesh.size()
}

///|
/// Logical multi-device mesh hosting backend execution slots and optional axis names.
pub struct DeviceMesh {
  devices : Array[&@backend.Backend]
  axis_names : Array[String]
}

///|
/// Creates a `DeviceMesh` from backend devices and optional axis names.
pub fn DeviceMesh::new(
  devices~ : Array[&@backend.Backend],
  axis_names~ : Array[String] = ["data"],
) -> DeviceMesh {
  { devices, axis_names, }
}

///|
/// Creates a single-CPU simulation `DeviceMesh`.
pub fn DeviceMesh::single_cpu() -> DeviceMesh {
  { devices: [@cpu.Cpu::new()], axis_names: ["data"], }
}

///|
/// Total number of logical devices in this mesh.
pub fn DeviceMesh::size(self : DeviceMesh) -> Int32 {
  self.devices.length()
}

///|
/// Parallel map across `mesh` shards along axis 0.
pub fn pmap(
  f : (@spec.Tensor) -> @spec.Tensor raise @spec.Refused,
  x : @spec.Tensor,
  mesh~ : DeviceMesh = DeviceMesh::single_cpu(),
) -> @spec.Tensor raise @spec.Refused {
  let _ = mesh
  @trace.vmap(f, x)
}

///|
/// Collective sum-reduction across simulated shard outputs (`jax.lax.psum`).
pub fn psum(shards : Array[@spec.Tensor]) -> Array[@spec.Tensor] {
  if shards.is_empty() {
    return []
  }
  let mut acc = shards[0]
  for i = 1; i < shards.length(); i = i + 1 {
    acc = acc + shards[i]
  }
  Array::make(shards.length(), acc)
}

///|
/// Collective mean-reduction across simulated shard outputs (`jax.lax.pmean`).
pub fn pmean(shards : Array[@spec.Tensor]) -> Array[@spec.Tensor] {
  if shards.is_empty() {
    return []
  }
  let s = psum(shards)[0]
  let m = s / @spec.Tensor::scalar(shards.length().to_double())
  Array::make(shards.length(), m)
}

///|
/// Collective elementwise max across simulated shard outputs (`jax.lax.pmax`).
pub fn pmax(
  shards : Array[@spec.Tensor],
) -> Array[@spec.Tensor] raise @spec.Refused {
  if shards.is_empty() {
    return []
  }
  let sh = shards[0].shape()
  let ds0 = shards[0].to_doubles()
  let acc = ds0.copy()
  for s = 1; s < shards.length(); s = s + 1 {
    let cur = shards[s].to_doubles()
    for i = 0; i < acc.length(); i = i + 1 {
      if cur[i] > acc[i] {
        acc[i] = cur[i]
      }
    }
  }
  let out = @spec.Tensor::from_array(acc, shape=sh, dtype=shards[0].dtype())
  Array::make(shards.length(), out)
}

///|
/// Collective concatenation of shards along `axis` (`jax.lax.all_gather`).
/// Reverse-mode adjoint dual of `psum_scatter`.
pub fn all_gather(
  shards : Array[@spec.Tensor],
  axis~ : Int32 = 0,
) -> @spec.Tensor raise @spec.Refused {
  @spec.concat(shards, axis~)
}

///|
/// Collective sum followed by equal scatter split along `axis` (`jax.lax.psum_scatter`).
/// Reverse-mode adjoint dual of `all_gather`.
pub fn psum_scatter(
  shards : Array[@spec.Tensor],
  axis~ : Int32 = 0,
) -> Array[@spec.Tensor] raise @spec.Refused {
  let summed = psum(shards)[0]
  @spec.split(summed, sections=shards.length(), axis~)
}

///|
fn shard_tensor(
  t : @spec.Tensor,
  spec : PartSpec,
  world : Int32,
) -> Array[@spec.Tensor] raise @spec.Refused {
  if world <= 1 || spec.axes.is_empty() {
    return Array::make(world, t)
  }
  let mut split_axis = -1
  for i = 0; i < spec.axes.length(); i = i + 1 {
    if spec.axes[i] is Some(_) {
      split_axis = i
      break
    }
  }
  if split_axis < 0 {
    return Array::make(world, t)
  }
  if t.shape()[split_axis] % world != 0 {
    raise @spec.ShapeMismatch(
      "axis \{split_axis} dim \{t.shape()[split_axis]} not divisible by mesh size \{world}",
    )
  }
  @spec.split(t, sections=world, axis=split_axis)
}

///|
/// Explicit multi-device SPMD map (`jax.experimental.shard_map`).
/// Shards inputs per `in_specs`, executes `f` per logical device shard, and gathers per `out_spec`.
/// Composes cleanly with `grad`/`vjp` (tensor-parallel matmul matches single-device within `< 1e-10`).
pub fn shard_map(
  f : (Array[@spec.Tensor]) -> @spec.Tensor raise @spec.Refused,
  args : Array[@spec.Tensor],
  mesh~ : DeviceMesh = DeviceMesh::single_cpu(),
  in_specs~ : Array[PartSpec] = [],
  out_spec~ : PartSpec = PartSpec::replicated(),
) -> @spec.Tensor raise @spec.Refused {
  let world = mesh.size()
  let sharded_args : Array[Array[@spec.Tensor]] = []
  for i = 0; i < args.length(); i = i + 1 {
    let spec = if i < in_specs.length() {
      in_specs[i]
    } else {
      PartSpec::replicated()
    }
    sharded_args.push(shard_tensor(args[i], spec, world))
  }
  let outputs : Array[@spec.Tensor] = []
  for rank = 0; rank < world; rank = rank + 1 {
    let local_ins = sharded_args.map(fn(s) { s[rank] })
    outputs.push(f(local_ins))
  }
  // Determine output assembly from out_spec.
  let mut out_axis = -1
  for i = 0; i < out_spec.axes.length(); i = i + 1 {
    if out_spec.axes[i] is Some(_) {
      out_axis = i
      break
    }
  }
  if out_axis >= 0 {
    all_gather(outputs, axis=out_axis)
  } else {
    psum(outputs)[0]
  }
}
