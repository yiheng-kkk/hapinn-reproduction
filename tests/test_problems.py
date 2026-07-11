from __future__ import annotations

import numpy as np
import torch

from hapinn.models import PINNSystem
from hapinn.problems import Helmholtz2DProblem, InversePoisson1DProblem, Poisson1DProblem


class ExactPoissonNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        return x + torch.sin(x) + torch.sin(2.0 * x) / 2.0 + torch.sin(3.0 * x) / 3.0 + torch.sin(4.0 * x) / 4.0 + torch.sin(9.0 * x) / 9.0


class ExactInversePoissonNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        return x + torch.sin(x) + torch.sin(2.0 * x) / 2.0 + torch.sin(3.0 * x) / 3.0 + torch.sin(4.0 * x) / 4.0


class ExactSourceNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        return torch.sin(x) + 2.0 * torch.sin(2.0 * x) + 3.0 * torch.sin(3.0 * x) + 4.0 * torch.sin(4.0 * x)


class ExactHelmholtzNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        return torch.sin(2.0 * torch.pi * x) * torch.sin(3.0 * torch.pi * y)


def test_poisson_residual_is_small_for_exact_solution() -> None:
    problem = Poisson1DProblem({"bounds": [[0.0, np.pi]]})
    system = PINNSystem(solution_net=ExactPoissonNet())
    coords = torch.linspace(0.1, np.pi - 0.1, 32).view(-1, 1).requires_grad_(True)
    residual = problem.residual(system, coords)
    assert torch.max(torch.abs(residual)).item() < 1e-4


def test_inverse_poisson_residual_is_small_for_exact_solution() -> None:
    problem = InversePoisson1DProblem({"bounds": [[0.0, np.pi]]})
    system = PINNSystem(solution_net=ExactInversePoissonNet(), field_nets={"source": ExactSourceNet()})
    coords = torch.linspace(0.1, np.pi - 0.1, 32).view(-1, 1).requires_grad_(True)
    residual = problem.residual(system, coords)
    assert torch.max(torch.abs(residual)).item() < 1e-4


def test_helmholtz_residual_is_small_for_exact_solution() -> None:
    problem = Helmholtz2DProblem({"bounds": [[-1.0, 1.0], [-1.0, 1.0]], "wave_number": 1.0, "a1": 2.0, "a2": 3.0})
    system = PINNSystem(solution_net=ExactHelmholtzNet())
    coords = torch.rand(64, 2) * 1.8 - 0.9
    coords.requires_grad_(True)
    residual = problem.residual(system, coords)
    assert torch.max(torch.abs(residual)).item() < 1e-3
