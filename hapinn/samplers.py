from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hapinn.utils import to_tensor


def _residual_magnitude(problem, system, coords: np.ndarray, device) -> np.ndarray:
    """Evaluate |residual| on candidate coordinates for adaptive resampling."""
    tensor = to_tensor(coords, device=device, requires_grad=True)
    residual = problem.residual(system, tensor)
    return residual.detach().abs().cpu().numpy().reshape(-1)


@dataclass
class ResampleEvent:
    """Small log payload returned after every sampler decision."""
    strategy: str
    step: int
    details: dict[str, Any]


class BaseSampler:
    """Base class shared by all residual-point refresh strategies."""

    def __init__(self, problem, config: dict, num_points: int, seed: int, device) -> None:
        self.problem = problem
        self.config = config
        self.num_points = num_points
        self.seed = seed
        self.device = device
        self.rng = np.random.default_rng(seed)

    def _next_seed(self) -> int:
        return int(self.rng.integers(0, np.iinfo(np.int32).max))

    def initial_points(self) -> np.ndarray:
        return self.problem.sample_residual_points(self.num_points, self._next_seed())

    def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
        return current, ResampleEvent(strategy="none", step=step, details={})

    def state_dict(self) -> dict[str, Any]:
        return {"rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "rng_state" in state:
            self.rng.bit_generator.state = state["rng_state"]


class FixedSampler(BaseSampler):
    pass


class RandomResampler(BaseSampler):
    def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
        period = int(self.config["period"])
        if period <= 0 or step % period != 0:
            return current, ResampleEvent(strategy="none", step=step, details={})
        points = self.problem.sample_residual_points(self.num_points, self._next_seed())
        return points, ResampleEvent(strategy="random", step=step, details={"num_points": self.num_points})


class RADSampler(BaseSampler):
    def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
        period = int(self.config["period"])
        if period <= 0 or step % period != 0:
            return current, ResampleEvent(strategy="none", step=step, details={})

        # RAD first creates a dense candidate pool, then re-samples according to
        # residual-weighted probabilities.
        dense_multiplier = int(self.config.get("dense_multiplier", 100))
        dense_cap = int(self.config.get("dense_cap", 100000))
        dense_size = min(max(self.num_points * dense_multiplier, self.num_points), dense_cap)
        candidates = self.problem.sample_residual_points(dense_size, self._next_seed())

        residuals = _residual_magnitude(self.problem, system, candidates, self.device)
        eps_power = np.power(np.maximum(residuals, 1e-12), float(self.config.get("rad_k", 1.0)))
        weights = eps_power / max(float(np.mean(eps_power)), 1e-12) + float(self.config.get("rad_c", 1.0))
        probabilities = weights / weights.sum()
        replace = dense_size < self.num_points
        indices = self.rng.choice(dense_size, size=self.num_points, replace=replace, p=probabilities)
        points = candidates[indices].astype(np.float32)
        return points, ResampleEvent(
            strategy="rad",
            step=step,
            details={"dense_size": dense_size, "max_residual": float(residuals.max())},
        )


class HASampler(BaseSampler):
    def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
        period = int(self.config["period"])
        if period <= 0 or step % period != 0:
            return current, ResampleEvent(strategy="none", step=step, details={})

        # HA alternates between a pure random refresh and an adaptive refresh.
        # Odd resample periods keep exploration; even periods exploit high-error regions.
        if step % (2 * period) != 0:
            points = self.problem.sample_residual_points(self.num_points, self._next_seed())
            return points, ResampleEvent(strategy="random", step=step, details={"num_points": self.num_points})

        candidate_multiplier = float(self.config.get("candidate_multiplier", 1.0))
        candidate_size = max(self.num_points, int(round(candidate_multiplier * self.num_points)))
        candidate_source = str(self.config.get("candidate_source", "current")).lower()
        if candidate_source not in {"current", "fresh"}:
            raise KeyError(f"Unsupported HA candidate source '{candidate_source}'.")

        # "current" lets HA refine the existing cloud; "fresh" rebuilds the
        # candidate pool from scratch before ranking by residual magnitude.
        if candidate_source == "current":
            if candidate_size <= len(current):
                candidates = current.astype(np.float32, copy=False)
            else:
                num_extra = candidate_size - len(current)
                extra = self.problem.sample_residual_points(num_extra, self._next_seed())
                candidates = np.concatenate([current, extra], axis=0).astype(np.float32, copy=False)
        else:
            candidates = self.problem.sample_residual_points(candidate_size, self._next_seed())
        residuals = _residual_magnitude(self.problem, system, candidates, self.device)

        top_fraction = float(self.config.get("adaptive_top_fraction", 0.5))
        num_top = min(candidate_size, max(1, int(round(top_fraction * self.num_points))))
        top_indices = np.argsort(residuals)[-num_top:]
        top_points = candidates[top_indices]
        num_random = self.num_points - num_top

        if num_random > 0:
            random_points = self.problem.sample_residual_points(num_random, self._next_seed())
            points = np.concatenate([top_points, random_points], axis=0)
        else:
            points = top_points

        return points.astype(np.float32), ResampleEvent(
            strategy="adaptive",
            step=step,
            details={
                "candidate_size": candidate_size,
                "candidate_source": candidate_source,
                "num_top": num_top,
                "num_random": num_random,
                "max_residual": float(residuals.max()),
                "candidate_points": candidates,
                "top_points": top_points,
            },
        )


def build_sampler(problem, sampler_config: dict, num_points: int, seed: int, device) -> BaseSampler:
    name = sampler_config["name"].lower()
    # This registry is the first place to update when introducing a new sampler.
    mapping = {
        "fixed": FixedSampler,
        "random_r": RandomResampler,
        "random-r": RandomResampler,
        "rad": RADSampler,
        "ha": HASampler,
    }
    if name not in mapping:
        raise KeyError(f"Unsupported sampler '{name}'.")
    return mapping[name](problem, sampler_config, num_points, seed, device)
