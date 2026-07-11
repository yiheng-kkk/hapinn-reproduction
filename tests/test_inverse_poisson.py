from __future__ import annotations

import numpy as np

from hapinn.problems import InversePoisson1DProblem


def test_inverse_poisson_observations_exclude_boundaries() -> None:
    problem = InversePoisson1DProblem(
        {
            "bounds": [[0.0, np.pi]],
            "num_residual": 40,
            "num_boundary": 2,
            "num_initial": 0,
            "num_observation": 28,
            "include_boundary_observations": False,
        }
    )
    coords, targets = problem.sample_observation_data(28, seed=0)

    assert coords.shape == (28, 1)
    assert targets.shape == (28, 1)
    assert float(coords.min()) > 0.0
    assert float(coords.max()) < float(np.pi)


def test_inverse_poisson_observations_include_boundaries_by_default() -> None:
    problem = InversePoisson1DProblem(
        {
            "bounds": [[0.0, np.pi]],
            "num_residual": 40,
            "num_boundary": 2,
            "num_initial": 0,
            "num_observation": 28,
        }
    )
    coords, _ = problem.sample_observation_data(28, seed=0)

    assert coords.shape == (28, 1)
    assert float(coords.min()) == 0.0
    assert np.isclose(float(coords.max()), float(np.pi))
