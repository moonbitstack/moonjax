///|
async fn main {
  @cli.run(@ast.JaxGenerator::new(), @env.args()[1:])
}
