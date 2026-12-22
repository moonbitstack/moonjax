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

///|
/// Valid conv1d output length is strictly positive whenever padded input covers effective kernel.
pub fn conv1d_output_len_valid(
  in_len : Int32,
  eff_k : Int32,
  stride : Int32,
  padding : Int32,
) -> Int32 where {
  proof_require: in_len >= 1 &&
  eff_k >= 1 &&
  stride >= 1 &&
  padding >= 0 &&
  in_len <= 100000 &&
  padding <= 10000 &&
  in_len + 2 * padding >= eff_k,
  proof_ensure: out_len => out_len >= 1,
} {
  (in_len + 2 * padding - eff_k) / stride + 1
}

///|
/// Gather/scatter index strictly falls inside target axis dimension `[0, dim)`.
pub fn gather_scatter_index_in_bounds(
  idx : Int32,
  dim : Int32,
) -> Bool where {
  proof_require: dim > 0 && idx >= 0 && idx < dim,
  proof_ensure: result => result,
} {
  idx >= 0 && idx < dim
}

///|
/// Inclusive parallel associative scan preserves sequence length exactly.
pub fn associative_scan_len_conserved(
  in_len : Int32,
  out_len : Int32,
) -> Bool where {
  proof_require: in_len >= 0 && out_len == in_len,
  proof_ensure: result => result && out_len == in_len,
} {
  out_len == in_len
}

///|
/// Bounded symbolic dimension propagation keeps interval bounds monotone and ordered.
pub fn sym_dim_bound_monotone(
  lo1 : Int32,
  hi1 : Int32,
  lo2 : Int32,
  hi2 : Int32,
) -> Bool where {
  proof_require: lo1 >= 1 &&
  hi1 >= lo1 &&
  lo2 >= 1 &&
  hi2 >= lo2 &&
  hi1 <= 10000 &&
  hi2 <= 10000,
  proof_ensure: result => result,
} {
  lo1 + lo2 <= hi1 + hi2 && lo1 + lo2 >= 2
}

///|
/// Reindex tile start/end coordinates remain inside allocated tensor bounds.
pub fn reindex_tile_in_bounds(
  start : Int32,
  tile_len : Int32,
  dim : Int32,
) -> Bool where {
  proof_require: dim > 0 &&
  start >= 0 &&
  tile_len >= 1 &&
  dim <= 1000000 &&
  start <= dim - tile_len,
  proof_ensure: result => result,
} {
  start + tile_len <= dim
}

///|
/// Multi-axis `PartSpec` shard product divides total world device count evenly.
pub fn part_spec_divides_world(
  d0 : Int32,
  d1 : Int32,
  world : Int32,
) -> Bool where {
  proof_require: d0 >= 1 &&
  d1 >= 1 &&
  d0 <= 1024 &&
  d1 <= 1024 &&
  world == d0 * d1,
  proof_ensure: result => result,
} {
  world % d0 == 0 && world / d0 == d1
}

///|
/// Deduplicating tied `VarRef` slots in `@tree.split` never increases leaf count (`|leaves| <= |refs|`).
pub fn graph_split_dedup_le_refs(
  unique_leaves : Int32,
  total_refs : Int32,
) -> Bool where {
  proof_require: total_refs >= 0 &&
  unique_leaves >= 0 &&
  unique_leaves <= total_refs,
  proof_ensure: result => result,
} {
  unique_leaves <= total_refs
}
