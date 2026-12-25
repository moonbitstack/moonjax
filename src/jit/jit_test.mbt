///|
test "jit caches compilation and lowers to moonggml" {
  let compiled = @jit.jit(
    fn(args) {
      let x = args[0]
      [x * x + @spec.Tensor::scalar(2.0) * x]
    },
    donate_argnums=[0],
  )
  let a = @spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  let r1 = compiled.call([a])[0].to_doubles()
  assert_true(compiled.used_ggml())
  let r2 = compiled.call([a])[0].to_doubles()
  assert_eq(compiled.compile_count(), 1)
  assert_true((r1[0] - 3.0).abs() < 1.0e-5)
  assert_true((r1[1] - 8.0).abs() < 1.0e-5)
  assert_true((r2[2] - 15.0).abs() < 1.0e-5)

  let pm = @jit.pmap(z => z + @spec.Tensor::scalar(1.0), a).to_doubles()
  assert_true((pm[0] - 2.0).abs() < 1.0e-6)
}

///|
test "JitConfig::resolve merges overrides via moonknob and validates donate_argnums" {
  let base = @jit.JitConfig::default()
  let merged = @jit.JitConfig::resolve(
    config=base,
    donate_argnums=[0, 2],
    on_retrace=@jit.Refuse,
  )
  assert_eq(merged.donate_argnums, [0, 2])
  assert_eq(merged.on_retrace, @jit.Refuse)
  // Base-wins keeps config fields while recording clashes
  let mut clashed : Array[String] = []
  let kept = @jit.JitConfig::resolve(
    config=merged,
    on_retrace=@jit.Warn,
    wins=@moonknob.Base,
    clash=@moonknob.Handle(c => {
      clashed = c.names
      c.merged
    }),
  )
  assert_eq(kept.on_retrace, @jit.Refuse)
  assert_eq(clashed, ["on_retrace"])
  // Negative donate index must raise InvalidArgument
  let mut rejected = false
  let _ = @jit.JitConfig::resolve(donate_argnums=[-1]) catch {
    @spec.InvalidArgument(_) => {
      rejected = true
      base
    }
    _ => base
  }
  assert_true(rejected)
}
