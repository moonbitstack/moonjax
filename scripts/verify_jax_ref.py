"""Independent PyTorch 2.11.0 + finite-difference oracle for moonjax."""

import torch
import torch.func as tf


def rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2


def mlp_loss(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    h = torch.tanh(x @ w1)
    y = h @ w2
    return (y * y).sum()


def main() -> None:
    x = torch.tensor([1.2, 1.5], dtype=torch.float64)
    g = tf.grad(rosenbrock)(x)
    h = tf.hessian(rosenbrock)(x)
    print("rosen_val=", rosenbrock(x).item())
    print("rosen_grad=", g.tolist())
    print("rosen_hess=", h.reshape(-1).tolist())

    # Finite difference check
    eps = 1e-6
    fd = []
    for i in range(2):
        dx = torch.zeros_like(x)
        dx[i] = eps
        fd.append(((rosenbrock(x + dx) - rosenbrock(x - dx)) / (2 * eps)).item())
    print("rosen_fd=", fd)

    # 2-layer MLP (2 -> 4 -> 1, tanh, MSE)
    xm = torch.tensor([[0.5, -0.3]], dtype=torch.float64)
    w1 = torch.tensor(
        [[0.1, -0.2, 0.3, -0.4], [0.5, 0.1, -0.3, 0.2]], dtype=torch.float64
    )
    w2 = torch.tensor([[0.4], [-0.5], [0.2], [0.3]], dtype=torch.float64)
    gw1 = tf.grad(lambda w: mlp_loss(xm, w, w2))(w1)
    print("mlp_loss=", mlp_loss(xm, w1, w2).item())
    print("mlp_gw1=", gw1.reshape(-1).tolist())

    # vmap(grad(sum(z^3)))
    zb = torch.tensor([[1.0, 2.0], [3.0, -1.0]], dtype=torch.float64)
    vg = tf.vmap(tf.grad(lambda z: (z ** 3).sum()))(zb)
    print("vmap_grad=", vg.reshape(-1).tolist())


if __name__ == "__main__":
    main()
