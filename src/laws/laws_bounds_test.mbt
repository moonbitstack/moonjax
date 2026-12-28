///|
test "law helpers keep documented bounds" {
  assert_eq(@laws.trace_level_monotone(0, 1), true)
  assert_eq(@laws.trace_level_monotone(2, 1), false)
  assert_eq(@laws.vmap_axis_normalise(-1, 3), 2)
  assert_eq(@laws.vmap_axis_normalise(1, 3), 1)
  assert_eq(@laws.broadcast_rank_bound(2, 4), 4)
  assert_eq(@laws.broadcast_rank_bound(5, 1), 5)
  assert_eq(@laws.donate_argnum_valid(1, 3), true)
  assert_eq(@laws.donate_argnum_valid(3, 3), false)
  assert_eq(@laws.sharding_partition_bound(12, 4), 3)
}
