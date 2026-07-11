from __future__ import annotations

import numpy as np
import torch

from hapinn.models import PINNSystem
from hapinn.samplers import HASampler, RADSampler


class DummyProblem:
    input_dim = 1

    def __init__(self) -> None:
        self.bounds = np.array([[0.0, 1.0]], dtype=float)

    def sample_residual_points(self, n: int, seed: int) -> np.ndarray:
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=1, seed=seed)
        return qmc.scale(sampler.random(n=n), [0.0], [1.0]).astype(np.float32)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        return coords[:, 0:1]


class DummyNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.zeros(coords.shape[0], 1, device=coords.device)


def test_ha_sampler_cycles_between_random_and_adaptive() -> None:
    sampler = HASampler(
        problem=DummyProblem(),
        config={"name": "ha", "period": 2, "candidate_multiplier": 2.0, "candidate_source": "current", "adaptive_top_fraction": 0.5},
        num_points=10,
        seed=0,
        device=torch.device("cpu"),
    )
    system = PINNSystem(solution_net=DummyNet())
    current = sampler.initial_points()

    _, event_step_1 = sampler.maybe_resample(1, current, system)
    assert event_step_1.strategy == "none"

    current, event_step_2 = sampler.maybe_resample(2, current, system)
    assert event_step_2.strategy == "random"
    assert current.shape == (10, 1)

    current, event_step_4 = sampler.maybe_resample(4, current, system)
    assert event_step_4.strategy == "adaptive"
    assert current.shape == (10, 1)
    assert event_step_4.details["candidate_source"] == "current"
    assert event_step_4.details["num_top"] == 5
    assert event_step_4.details["num_random"] == 5
    assert event_step_4.details["top_points"].mean() > event_step_4.details["candidate_points"].mean()


def test_ha_sampler_can_use_fresh_candidate_pool() -> None:
    sampler = HASampler(
        problem=DummyProblem(),
        config={"name": "ha", "period": 2, "candidate_multiplier": 1.0, "candidate_source": "fresh", "adaptive_top_fraction": 0.5},
        num_points=10,
        seed=0,
        device=torch.device("cpu"),
    )
    system = PINNSystem(solution_net=DummyNet())
    current = np.full((10, 1), 0.05, dtype=np.float32)

    points, event = sampler.maybe_resample(4, current, system)
    assert event.strategy == "adaptive"
    assert points.shape == (10, 1)
    assert event.details["candidate_source"] == "fresh"
    assert not np.allclose(event.details["candidate_points"], current)


def test_rad_sampler_preserves_point_count() -> None:
    sampler = RADSampler(
        problem=DummyProblem(),
        config={"name": "rad", "period": 2, "rad_k": 1.0, "rad_c": 1.0, "dense_multiplier": 4, "dense_cap": 100},
        num_points=12,
        seed=0,
        device=torch.device("cpu"),
    )
    system = PINNSystem(solution_net=DummyNet())
    current = sampler.initial_points()
    points, event = sampler.maybe_resample(2, current, system)
    assert event.strategy == "rad"
    assert points.shape == (12, 1)
