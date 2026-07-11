from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from hapinn.models import PINNSystem
from hapinn.problems import BurgersProblem, Helmholtz2DProblem, InversePoisson1DProblem
from hapinn.workflow import compute_loss_terms


ROOT = Path(__file__).resolve().parents[1]


class ZeroNet(torch.nn.Module):
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.zeros(coords.shape[0], 1, device=coords.device)


def test_burgers_hard_constraint_respects_initial_and_boundary_conditions() -> None:
    problem = BurgersProblem({"bounds": [[-1.0, 1.0], [0.0, 1.0]]})
    coords = torch.tensor(
        [
            [-0.3, 0.0],
            [0.5, 0.0],
            [-1.0, 0.4],
            [1.0, 0.7],
        ],
        dtype=torch.float32,
    )
    raw = torch.full((coords.shape[0], 1), 2.5)
    transformed = problem.solution_transform(coords, raw)
    assert torch.allclose(transformed[0:2], -torch.sin(torch.pi * coords[0:2, 0:1]), atol=1e-6)
    assert torch.allclose(transformed[2:], torch.zeros(2, 1), atol=1e-6)


def test_helmholtz_hard_constraint_respects_boundary_conditions() -> None:
    problem = Helmholtz2DProblem({"bounds": [[-1.0, 1.0], [-1.0, 1.0]], "wave_number": 1.0, "a1": 2.0, "a2": 3.0})
    coords = torch.tensor(
        [
            [-1.0, 0.2],
            [1.0, -0.4],
            [0.3, -1.0],
            [0.7, 1.0],
        ],
        dtype=torch.float32,
    )
    raw = torch.full((coords.shape[0], 1), 1.7)
    transformed = problem.solution_transform(coords, raw)
    assert torch.allclose(transformed, torch.zeros_like(transformed), atol=1e-6)


def test_inverse_loss_contains_observation_term() -> None:
    problem = InversePoisson1DProblem({"bounds": [[0.0, np.pi]]})
    system = PINNSystem(solution_net=ZeroNet(), field_nets={"source": ZeroNet()})
    residual_coords = torch.linspace(0.0, np.pi, 8).view(-1, 1).requires_grad_(True)
    observation_coords = torch.linspace(0.0, np.pi, 6).view(-1, 1)
    observation_targets = torch.ones(6, 1)
    terms = compute_loss_terms(
        problem,
        system,
        residual_coords,
        {"observation_coords": observation_coords, "observation_targets": observation_targets},
    )
    assert "observation" in terms
    assert terms["observation"].item() > 0.0


def test_train_can_resume_from_checkpoint(tmp_path: Path) -> None:
    output_root = tmp_path / "resume_artifacts"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hapinn",
            "train",
            "--config",
            "configs/poisson_1d.yaml",
            "--set",
            "train.steps=2",
            "--set",
            "train.save_every=1",
            "--set",
            "train.log_every=1",
            "--set",
            "train.device=cpu",
            "--set",
            "problem.num_residual=8",
            "--set",
            f"output.root={output_root}",
        ],
        cwd=ROOT,
        check=True,
    )

    run_dir = output_root / "poisson_1d" / "fixed" / "seed_000"
    checkpoint = run_dir / "checkpoint.pt"
    assert checkpoint.exists()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "hapinn",
            "train",
            "--config",
            "configs/poisson_1d.yaml",
            "--set",
            "train.steps=4",
            "--set",
            "train.save_every=1",
            "--set",
            "train.log_every=1",
            "--set",
            "train.device=cpu",
            "--set",
            "problem.num_residual=8",
            "--set",
            f"output.root={output_root}",
            "--set",
            f"train.resume_checkpoint={checkpoint}",
        ],
        cwd=ROOT,
        check=True,
    )

    metrics = json.loads((run_dir / "metrics.json").read_text())
    history = json.loads((run_dir / "train_history.json").read_text())
    assert metrics["num_steps"] == 4
    assert history["steps"][-1] == 4
