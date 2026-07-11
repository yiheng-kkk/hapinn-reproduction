from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from hapinn.models import build_system
from hapinn.problems import build_problem
from hapinn.utils import ensure_dir, relative_l2_error, to_tensor


def prepare_static_training_data(problem, config: dict, device: torch.device, seed: int) -> dict[str, torch.Tensor]:
    """Sample boundary/initial/observation sets once and keep them fixed."""
    problem_cfg = config["problem"]
    static_data: dict[str, torch.Tensor] = {}

    boundary_count = int(problem_cfg.get("num_boundary", 0))
    if boundary_count > 0:
        sampled = problem.sample_boundary_data(boundary_count, seed)
        if sampled is not None:
            coords, targets = sampled
            static_data["boundary_coords"] = to_tensor(coords, device=device, requires_grad=False)
            static_data["boundary_targets"] = to_tensor(targets, device=device, requires_grad=False)

    initial_count = int(problem_cfg.get("num_initial", 0))
    if initial_count > 0:
        sampled = problem.sample_initial_data(initial_count, seed)
        if sampled is not None:
            coords, targets = sampled
            static_data["initial_coords"] = to_tensor(coords, device=device, requires_grad=False)
            static_data["initial_targets"] = to_tensor(targets, device=device, requires_grad=False)

    observation_count = int(problem_cfg.get("num_observation", 0))
    if observation_count > 0:
        sampled = problem.sample_observation_data(observation_count, seed)
        if sampled is not None:
            coords, targets = sampled
            static_data["observation_coords"] = to_tensor(coords, device=device, requires_grad=False)
            static_data["observation_targets"] = to_tensor(targets, device=device, requires_grad=False)

    return static_data


def compute_loss_terms(problem, system, residual_coords: torch.Tensor, static_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    terms: dict[str, torch.Tensor] = {}
    residual = problem.residual(system, residual_coords)
    terms["residual"] = torch.mean(residual.square())

    if "boundary_coords" in static_data:
        pred = system.solution(static_data["boundary_coords"])
        target = static_data["boundary_targets"]
        terms["boundary"] = torch.mean((pred - target).square())

    if "initial_coords" in static_data:
        pred = system.solution(static_data["initial_coords"])
        target = static_data["initial_targets"]
        terms["initial"] = torch.mean((pred - target).square())

    if "observation_coords" in static_data:
        pred = system.solution(static_data["observation_coords"])
        target = static_data["observation_targets"]
        terms["observation"] = torch.mean((pred - target).square())

    return terms


def combine_weighted_loss(terms: dict[str, torch.Tensor], weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    total = None
    scalar_terms: dict[str, float] = {}
    for name, value in terms.items():
        weighted = weights.get(name, 1.0) * value
        total = weighted if total is None else total + weighted
        scalar_terms[name] = float(value.detach().cpu().item())
    if total is None:
        raise RuntimeError("No loss terms were produced.")
    return total, scalar_terms


def build_problem_and_system(config: dict, device: torch.device):
    """Build the PDE problem first, then build the model against that problem."""
    problem = build_problem(config["problem"])
    system = build_system(problem, config["model"]).to(device)
    return problem, system


def evaluate_system(problem, system, config: dict, device: torch.device) -> dict[str, Any]:
    system.eval()
    coords_np, grid_meta = problem.evaluation_grid(int(config["eval"]["grid_size"]))
    coords = to_tensor(coords_np, device=device, requires_grad=False)

    with torch.no_grad():
        solution_pred = system.solution(coords).detach().cpu().numpy().astype(np.float32)

    solution_true = problem.exact_solution(coords_np).astype(np.float32)
    metrics: dict[str, Any] = {
        "solution_l2_relative_error": relative_l2_error(solution_pred, solution_true),
    }

    field_payload: dict[str, np.ndarray] = {}
    for field_name in problem.field_names():
        with torch.no_grad():
            pred = system.field(field_name, coords).detach().cpu().numpy().astype(np.float32)
        truth = problem.exact_field(field_name, coords_np).astype(np.float32)
        metrics[f"{field_name}_l2_relative_error"] = relative_l2_error(pred, truth)
        field_payload[f"{field_name}_pred"] = pred
        field_payload[f"{field_name}_true"] = truth

    return {
        "metrics": metrics,
        "predictions": {
            "coords": coords_np,
            "solution_pred": solution_pred,
            "solution_true": solution_true,
            **field_payload,
        },
        "grid": grid_meta,
    }


def create_run_dir(config: dict) -> Path:
    """Create the canonical artifact path root/experiment/method/seed_xxx."""
    output_cfg = config["output"]
    seed = int(config["train"]["seed"])
    run_dir = (
        Path(output_cfg["root"])
        / output_cfg["experiment_name"]
        / output_cfg["method_name"]
        / f"seed_{seed:03d}"
    )
    return ensure_dir(run_dir)


def save_predictions(run_dir: Path, payload: dict[str, Any]) -> None:
    grid = payload["grid"]
    predictions = payload["predictions"]
    np.savez(
        run_dir / "predictions.npz",
        **predictions,
        grid_shape=np.asarray(grid["shape"], dtype=np.int32),
        axis_names=np.asarray(grid["axis_names"]),
        **{f"axis_{idx}": np.asarray(axis) for idx, axis in enumerate(grid["axes"])},
    )


def save_checkpoint(run_dir: Path, system, optimizer, config: dict, history: dict[str, Any], step: int) -> None:
    save_checkpoint_bundle(
        run_dir=run_dir,
        system=system,
        optimizer=optimizer,
        sampler=None,
        residual_points=np.empty((0, 0), dtype=np.float32),
        config=config,
        history=history,
        step=step,
    )


def save_checkpoint_bundle(
    run_dir: Path,
    system,
    optimizer,
    sampler,
    residual_points: np.ndarray,
    config: dict[str, Any],
    history: dict[str, Any],
    step: int,
) -> None:
    payload = {
        "model_state": system.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "sampler_state": sampler.state_dict() if sampler is not None and hasattr(sampler, "state_dict") else {},
        "residual_points": np.asarray(residual_points, dtype=np.float32),
        "config": config,
        "history": history,
        "step": step,
    }
    checkpoints_dir = ensure_dir(run_dir / "checkpoints")
    torch.save(
        payload,
        run_dir / "checkpoint.pt",
    )
    torch.save(payload, checkpoints_dir / f"checkpoint_step_{step:06d}.pt")


def load_system_from_checkpoint(config: dict, checkpoint_path: str | Path, device: torch.device):
    problem, system = build_problem_and_system(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    system.load_state_dict(checkpoint["model_state"])
    return problem, system, checkpoint
