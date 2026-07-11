from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from hapinn.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a HA-PINN run directory.")
    parser.add_argument("--run-dir", required=True, help="Run directory under artifacts/.")
    return parser.parse_args()


def plot_1d(run_dir: Path, problem_name: str, payload: np.lib.npyio.NpzFile) -> None:
    coords = payload["coords"][:, 0]
    pred = payload["solution_pred"][:, 0]
    truth = payload["solution_true"][:, 0]
    error = np.abs(pred - truth)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(coords, truth, label="true", linewidth=2)
    axes[0].plot(coords, pred, label="pred", linestyle="--")
    axes[0].set_title(f"{problem_name}: solution")
    axes[0].legend()

    axes[1].plot(coords, error, color="tab:red")
    axes[1].set_title("absolute error")
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "solution.png", dpi=200)
    plt.close(fig)

    if "source_pred" in payload:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(coords, payload["source_true"][:, 0], label="true", linewidth=2)
        axes[0].plot(coords, payload["source_pred"][:, 0], label="pred", linestyle="--")
        axes[0].set_title("source field")
        axes[0].legend()

        axes[1].plot(coords, np.abs(payload["source_true"][:, 0] - payload["source_pred"][:, 0]), color="tab:red")
        axes[1].set_title("source absolute error")
        fig.tight_layout()
        fig.savefig(run_dir / "plots" / "source.png", dpi=200)
        plt.close(fig)


def plot_2d(run_dir: Path, problem_name: str, payload: np.lib.npyio.NpzFile) -> None:
    shape = tuple(int(x) for x in payload["grid_shape"])
    axis_0 = payload["axis_0"]
    axis_1 = payload["axis_1"]
    xx, yy = np.meshgrid(axis_0, axis_1, indexing="ij")

    true = payload["solution_true"].reshape(shape)
    pred = payload["solution_pred"].reshape(shape)
    error = np.abs(pred - true)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, values, title in zip(
        axes,
        (true, pred, error),
        ("true", "pred", "abs error"),
    ):
        contour = ax.contourf(xx, yy, values, levels=40, cmap="viridis")
        fig.colorbar(contour, ax=ax)
        ax.set_title(f"{problem_name}: {title}")
        ax.set_xlabel(str(payload["axis_names"][0]))
        ax.set_ylabel(str(payload["axis_names"][1]))
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "solution.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    ensure_dir(run_dir / "plots")

    with (run_dir / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    payload = np.load(run_dir / "predictions.npz", allow_pickle=True)
    problem_name = config["problem"]["name"]
    if config["problem"]["name"] in {"poisson_1d", "inverse_poisson_1d"}:
        plot_1d(run_dir, problem_name, payload)
    else:
        plot_2d(run_dir, problem_name, payload)

    print(f"Plots written to {run_dir / 'plots'}")


if __name__ == "__main__":
    main()
