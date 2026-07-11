from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


RUNS = [
    ("configs/poisson_1d.yaml", ["sampler.name=fixed", "output.method_name=fixed"]),
    ("configs/poisson_1d.yaml", ["sampler.name=ha", "output.method_name=ha"]),
    ("configs/burgers.yaml", ["sampler.name=fixed", "output.method_name=fixed"]),
    ("configs/burgers.yaml", ["sampler.name=ha", "output.method_name=ha"]),
    ("configs/inverse_poisson_1d.yaml", ["sampler.name=fixed", "output.method_name=fixed"]),
    ("configs/inverse_poisson_1d.yaml", ["sampler.name=ha", "output.method_name=ha"]),
    ("configs/helmholtz_2d.yaml", ["sampler.name=fixed", "output.method_name=fixed"]),
    ("configs/helmholtz_2d.yaml", ["sampler.name=ha", "output.method_name=ha"]),
    (
        "configs/helmholtz_2d.yaml",
        ["sampler.name=ha", "model.use_feature_embedding=true", "output.method_name=e_pinn_ha"],
    ),
]


def main() -> None:
    for config_path, overrides in RUNS:
        cmd = [
            sys.executable,
            "-m",
            "hapinn",
            "train",
            "--config",
            config_path,
            "--set",
            "train.steps=30",
            "--set",
            "train.log_every=10",
            "--set",
            "train.save_every=30",
            "--set",
            "output.root=artifacts_smoke",
        ]
        for override in overrides:
            cmd.extend(["--set", override])
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
