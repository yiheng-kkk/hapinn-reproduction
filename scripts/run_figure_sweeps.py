from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def metrics_for_run(output_root: str, experiment_name: str, method_name: str, seed: int) -> dict | None:
    run_dir = ROOT / output_root / experiment_name / method_name / f"seed_{seed:03d}"
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text())


def done(output_root: str, experiment_name: str, method_name: str, seed: int, min_steps: int | None = None) -> bool:
    metrics = metrics_for_run(output_root, experiment_name, method_name, seed)
    if metrics is None:
        return False
    if min_steps is not None and int(metrics.get("num_steps", -1)) < min_steps:
        return False
    return True


def resume_overrides(output_root: str, experiment_name: str, method_name: str, seed: int, min_steps: int | None = None) -> list[str]:
    if min_steps is None:
        return []
    metrics = metrics_for_run(output_root, experiment_name, method_name, seed)
    if metrics is None or int(metrics.get("num_steps", -1)) >= min_steps:
        return []
    checkpoint_path = ROOT / output_root / experiment_name / method_name / f"seed_{seed:03d}" / "checkpoint.pt"
    if checkpoint_path.exists():
        return [f"train.resume_checkpoint={checkpoint_path}"]
    return []


def fig4a(seeds: list[int]) -> None:
    python = sys.executable
    for nr in range(8, 31, 2):
        output_root = f"artifacts_fig4a/nr_{nr:03d}"
        for seed in seeds:
            for method, extra in [
                ("fixed", []),
                ("random_r", ["sampler.name=random_r"]),
                ("rad", ["sampler.name=rad"]),
                ("ha", ["sampler.name=ha"]),
            ]:
                if done(output_root, "poisson_1d", method, seed):
                    continue
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    "configs/poisson_1d.yaml",
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    f"problem.num_residual={nr}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def fig4b(seeds: list[int]) -> None:
    python = sys.executable
    for seed in seeds:
        for method, extra in [
            ("fixed", []),
            ("random_r", ["sampler.name=random_r"]),
            ("rad", ["sampler.name=rad"]),
            ("ha", ["sampler.name=ha"]),
        ]:
            if done("artifacts_fig4b", "poisson_1d", method, seed):
                continue
            cmd = [
                python,
                "-m",
                "hapinn",
                "train",
                "--config",
                "configs/poisson_1d.yaml",
                "--set",
                f"train.seed={seed}",
                "--set",
                "output.root=artifacts_fig4b",
                "--set",
                f"output.method_name={method}",
                "--set",
                "problem.num_residual=26",
                "--set",
                "train.steps=80000",
                "--set",
                "train.save_every=10000",
                "--set",
                "train.track_eval_error=true",
            ]
            for override in extra:
                cmd.extend(["--set", override])
            run(cmd)


def fig10(seeds: list[int], config_path: str, output_root: str) -> None:
    python = sys.executable
    experiment_name = "inverse_poisson_1d" if "inverse_poisson_1d" in config_path else "inverse_poisson_1d_weighted"
    for nr in [20, 25, 30, 35, 40, 45, 50]:
        count = 28 if nr >= 28 else nr
        for seed in seeds:
            for method, extra in [("fixed", []), ("ha", ["sampler.name=ha"])]:
                if done(f"{output_root}/nr_{nr:03d}", experiment_name, method, seed):
                    continue
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    config_path,
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}/nr_{nr:03d}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    f"problem.num_residual={nr}",
                    "--set",
                    f"problem.num_observation={count}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def fig14(seeds: list[int]) -> None:
    python = sys.executable
    expected_steps = 20000
    for nr in range(100, 801, 100):
        output_root = f"artifacts_fig14/nr_{nr:03d}"
        for seed in seeds:
            method_specs = [
                ("fixed", []),
                ("ha", ["sampler.name=ha"]),
                ("e_pinn_ha", ["sampler.name=ha", "model.use_feature_embedding=true"]),
            ]
            for method, extra in method_specs:
                if done(output_root, "helmholtz_2d", method, seed, min_steps=expected_steps):
                    continue
                extra = [*extra, *resume_overrides(output_root, "helmholtz_2d", method, seed, min_steps=expected_steps)]
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    "configs/helmholtz_2d.yaml",
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    f"problem.num_residual={nr}",
                    "--set",
                    f"train.steps={expected_steps}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def fig5(seeds: list[int]) -> None:
    python = sys.executable
    for seed in seeds:
        for method, extra in [("fixed", []), ("ha", ["sampler.name=ha"])]:
            if done("artifacts_fig5", "poisson_2d", method, seed):
                continue
            cmd = [
                python,
                "-m",
                "hapinn",
                "train",
                "--config",
                "configs/poisson_2d.yaml",
                "--set",
                f"train.seed={seed}",
                "--set",
                "output.root=artifacts_fig5",
                "--set",
                f"output.method_name={method}",
                "--set",
                "problem.num_residual=300",
            ]
            for override in extra:
                cmd.extend(["--set", override])
            run(cmd)


def fig6a(seeds: list[int]) -> None:
    python = sys.executable
    for nr in [200, 250, 300, 350, 400, 450, 500, 550]:
        output_root = f"artifacts_fig6a/nr_{nr:03d}"
        for seed in seeds:
            for method, extra in [
                ("fixed", []),
                ("random_r", ["sampler.name=random_r"]),
                ("ha", ["sampler.name=ha"]),
            ]:
                if done(output_root, "poisson_2d", method, seed):
                    continue
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    "configs/poisson_2d.yaml",
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    f"problem.num_residual={nr}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def fig6b(seeds: list[int]) -> None:
    python = sys.executable
    for seed in seeds:
        for method, extra in [
            ("fixed", []),
            ("random_r", ["sampler.name=random_r"]),
            ("ha", ["sampler.name=ha"]),
        ]:
            if done("artifacts_fig6b", "poisson_2d", method, seed):
                continue
            cmd = [
                python,
                "-m",
                "hapinn",
                "train",
                "--config",
                "configs/poisson_2d.yaml",
                "--set",
                f"train.seed={seed}",
                "--set",
                "output.root=artifacts_fig6b",
                "--set",
                f"output.method_name={method}",
                "--set",
                "problem.num_residual=300",
                "--set",
                "train.steps=80000",
                "--set",
                "train.save_every=10000",
                "--set",
                "train.track_eval_error=true",
            ]
            for override in extra:
                cmd.extend(["--set", override])
            run(cmd)


def fig7(seeds: list[int]) -> None:
    python = sys.executable
    for seed in seeds:
        if done("artifacts_fig7", "poisson_2d", "ha", seed):
            continue
        cmd = [
            python,
            "-m",
            "hapinn",
            "train",
            "--config",
            "configs/poisson_2d.yaml",
            "--set",
            f"train.seed={seed}",
            "--set",
            "output.root=artifacts_fig7",
            "--set",
            "output.method_name=ha",
            "--set",
            "sampler.name=ha",
            "--set",
            "problem.num_residual=300",
            "--set",
            "train.resample_snapshot_steps=[400,4000,10000,20000]",
        ]
        run(cmd)


def fig11(seeds: list[int]) -> None:
    python = sys.executable
    for seed in seeds:
        for method, extra in [("fixed", []), ("ha", ["sampler.name=ha"])]:
            if done("artifacts_fig11", "inverse_diffusion_reaction_1d", method, seed):
                continue
            cmd = [
                python,
                "-m",
                "hapinn",
                "train",
                "--config",
                "configs/inverse_diffusion_reaction_1d.yaml",
                "--set",
                f"train.seed={seed}",
                "--set",
                "output.root=artifacts_fig11",
                "--set",
                f"output.method_name={method}",
                "--set",
                "problem.num_residual=9",
            ]
            for override in extra:
                cmd.extend(["--set", override])
            run(cmd)


def fig12(seeds: list[int]) -> None:
    python = sys.executable
    for nr in [6, 8, 10, 12, 14]:
        output_root = f"artifacts_fig12/nr_{nr:03d}"
        for seed in seeds:
            for method, extra in [("fixed", []), ("ha", ["sampler.name=ha"])]:
                if done(output_root, "inverse_diffusion_reaction_1d", method, seed):
                    continue
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    "configs/inverse_diffusion_reaction_1d.yaml",
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    f"problem.num_residual={nr}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def fig15(seeds: list[int]) -> None:
    python = sys.executable
    expected_steps = 20000
    periods = [5, 10, 20, 50, 100, 200, 500, 1000]
    for period in periods:
        output_root = f"artifacts_fig15/p_{period:04d}"
        for seed in seeds:
            for method, extra in [
                ("random_r", ["sampler.name=random_r"]),
                ("rad", ["sampler.name=rad"]),
                ("ha", ["sampler.name=ha"]),
            ]:
                if done(output_root, "burgers", method, seed, min_steps=expected_steps):
                    continue
                extra = [*extra, *resume_overrides(output_root, "burgers", method, seed, min_steps=expected_steps)]
                cmd = [
                    python,
                    "-m",
                    "hapinn",
                    "train",
                    "--config",
                    "configs/burgers.yaml",
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"output.root={output_root}",
                    "--set",
                    f"output.method_name={method}",
                    "--set",
                    "problem.num_residual=2500",
                    "--set",
                    f"sampler.period={period}",
                    "--set",
                    f"train.steps={expected_steps}",
                ]
                for override in extra:
                    cmd.extend(["--set", override])
                run(cmd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sweeps needed to reproduce selected paper figures.")
    parser.add_argument(
        "figure",
        choices=["fig4a", "fig4b", "fig5", "fig6a", "fig6b", "fig7", "fig10", "fig10_weighted", "fig11", "fig12", "fig14", "fig15"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="Seeds to execute.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.figure == "fig4a":
        fig4a(args.seeds)
    elif args.figure == "fig4b":
        fig4b(args.seeds)
    elif args.figure == "fig5":
        fig5(args.seeds)
    elif args.figure == "fig6a":
        fig6a(args.seeds)
    elif args.figure == "fig6b":
        fig6b(args.seeds)
    elif args.figure == "fig7":
        fig7(args.seeds)
    elif args.figure == "fig10":
        fig10(args.seeds, "configs/inverse_poisson_1d.yaml", "artifacts_fig10")
    elif args.figure == "fig10_weighted":
        fig10(args.seeds, "configs/inverse_poisson_1d_weighted.yaml", "artifacts_fig10_weighted")
    elif args.figure == "fig11":
        fig11(args.seeds)
    elif args.figure == "fig12":
        fig12(args.seeds)
    elif args.figure == "fig14":
        fig14(args.seeds)
    elif args.figure == "fig15":
        fig15(args.seeds)


if __name__ == "__main__":
    main()
