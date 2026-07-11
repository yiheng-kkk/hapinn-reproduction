from __future__ import annotations

import torch


def gradient(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    if not outputs.requires_grad:
        return torch.zeros_like(inputs)

    grad = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros_like(inputs)
    return grad


def partial_derivative(outputs: torch.Tensor, inputs: torch.Tensor, dim: int) -> torch.Tensor:
    return gradient(outputs, inputs)[:, dim : dim + 1]


def second_partial_derivative(outputs: torch.Tensor, inputs: torch.Tensor, dim: int) -> torch.Tensor:
    first = partial_derivative(outputs, inputs, dim)
    return gradient(first, inputs)[:, dim : dim + 1]


def laplacian(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    terms = [second_partial_derivative(outputs, inputs, dim) for dim in range(inputs.shape[1])]
    return sum(terms)
