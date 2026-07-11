from __future__ import annotations

import torch

from hapinn.problems import InversePoisson1DProblem


def test_inverse_poisson_hard_boundary_constraint_matches_endpoints() -> None:
    problem = InversePoisson1DProblem(
        {
            "bounds": [[0.0, 3.141592653589793]],
            "num_residual": 40,
            "num_boundary": 2,
            "num_initial": 0,
            "num_observation": 28,
            "hard_boundary_constraint": True,
        }
    )
    coords = torch.tensor([[0.0], [3.141592653589793], [1.0]], dtype=torch.float32)
    raw = torch.tensor([[10.0], [-5.0], [0.25]], dtype=torch.float32)
    values = problem.solution_transform(coords, raw)

    assert torch.isclose(values[0, 0], torch.tensor(0.0))
    assert torch.isclose(values[1, 0], torch.tensor(3.1415927), atol=1e-5)
    assert not torch.isclose(values[2, 0], coords[2, 0])
