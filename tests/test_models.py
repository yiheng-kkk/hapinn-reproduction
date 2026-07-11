from __future__ import annotations

import torch

from hapinn.models import build_system
from hapinn.problems import InversePoisson1DProblem


def test_parameter_nets_receive_feature_embedding_when_enabled() -> None:
    problem = InversePoisson1DProblem(
        {
            "bounds": [[0.0, 3.141592653589793]],
            "num_residual": 40,
            "num_boundary": 2,
            "num_initial": 0,
            "num_observation": 28,
        }
    )
    system = build_system(
        problem,
        {
            "width": 20,
            "depth": 5,
            "activation": "tanh",
            "use_feature_embedding": True,
            "fourier_dim": 8,
            "taylor_order": 3,
            "parameter_nets": [{"name": "source", "width": 20, "depth": 5, "activation": "tanh"}],
        },
    )

    assert system.solution_net.embedding is not None
    assert system.field_nets["source"].embedding is not None
    coords = torch.tensor([[0.1], [0.2]], dtype=torch.float32)
    output = system.field("source", coords)
    assert output.shape == (2, 1)
