///|
/// Nested trace levels strictly increase along the active trace stack.
pub fn trace_level_monotone(
  outer : Int32,
  inner : Int32,
) -> Bool where {
  proof_require: outer >= 0 && inner == outer + 1,
  proof_ensure: result => result && inner > outer,
} {
  inner > outer
}

///|
/// Normalising a negative vmap axis yields a valid axis index in `[0, ndim)`.
pub fn vmap_axis_normalise(
  axis : Int32,
  ndim : Int32,
) -> Int32 where {
  proof_require: ndim > 0 && axis >= -ndim && axis < ndim,
  proof_ensure: result => result >= 0 && result < ndim,
} {
  if axis < 0 {
    axis + ndim
  } else {
    axis
  }
}

///|
/// Broadcast output rank is at least the maximum of both operand ranks.
pub fn broadcast_rank_bound(
  r1 : Int32,
  r2 : Int32,
) -> Int32 where {
  proof_require: r1 >= 0 && r2 >= 0,
  proof_ensure: result => result >= r1 && result >= r2,
} {
  if r1 >= r2 {
    r1
  } else {
    r2
  }
}

///|
/// Donated argument index must fall within function arity.
pub fn donate_argnum_valid(
  idx : Int32,
  arity : Int32,
) -> Bool where {
  proof_require: arity > 0 && idx >= 0 && idx < arity,
  proof_ensure: result => result,
} {
  idx >= 0 && idx < arity
}

///|
/// Evenly partitioned pmap shard size never exceeds total leading dimension.
pub fn sharding_partition_bound(
  total : Int32,
  shards : Int32,
) -> Int32 where {
  proof_require: total >= 0 && shards > 0 && total % shards == 0,
  proof_ensure: result => result >= 0 && result * shards == total,
} {
  total / shards
}
