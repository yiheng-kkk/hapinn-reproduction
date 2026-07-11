from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


EXPERIMENTS = [
    ("configs/poisson_1d.yaml", "fixed", []),
    ("configs/poisson_1d.yaml", "random_r", ["sampler.name=random_r"]),
    ("configs/poisson_1d.yaml", "rad", ["sampler.name=rad"]),
    ("configs/poisson_1d.yaml", "ha", ["sampler.name=ha"]),
    ("configs/burgers.yaml", "fixed", []),
    ("configs/burgers.yaml", "random_r", ["sampler.name=random_r"]),
    ("configs/burgers.yaml", "rad", ["sampler.name=rad"]),
    ("configs/burgers.yaml", "ha", ["sampler.name=ha"]),
    ("configs/inverse_poisson_1d.yaml", "fixed", []),
    ("configs/inverse_poisson_1d.yaml", "ha", ["sampler.name=ha"]),
    ("configs/helmholtz_2d.yaml", "fixed", []),
    ("configs/helmholtz_2d.yaml", "ha", ["sampler.name=ha"]),
    (
        "configs/helmholtz_2d.yaml",
        "e_pinn_ha",
        ["sampler.name=ha", "model.use_feature_embedding=true"],
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the core HA-PINN experiment matrix.")
    parser.add_argument("--output-root", default="artifacts", help="Artifact root directory.")
    parser.add_argument("--steps", type=int, default=None, help="Override train.steps for all runs.")
    parser.add_argument("--log-every", type=int, default=None, help="Override train.log_every for all runs.")
    parser.add_argument("--save-every", type=int, default=None, help="Override train.save_every for all runs.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="Seed list to execute.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for seed in args.seeds:
        for config_path, method_name, method_overrides in EXPERIMENTS:
            cmd = [
                sys.executable,
                "-m",
                "hapinn",
                "train",
                "--config",
                config_path,
                "--set",
                f"train.seed={seed}",
                "--set",
                f"output.root={args.output_root}",
                "--set",
                f"output.method_name={method_name}",
            ]
            if args.steps is not None:
                cmd.extend(["--set", f"train.steps={args.steps}"])
            if args.log_every is not None:
                cmd.extend(["--set", f"train.log_every={args.log_every}"])
            if args.save_every is not None:
                cmd.extend(["--set", f"train.save_every={args.save_every}"])
            for override in method_overrides:
                cmd.extend(["--set", override])
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
