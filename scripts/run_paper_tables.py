from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def done(output_root: str, experiment_name: str, method_name: str, seed: int) -> bool:
    run_dir = ROOT / output_root / experiment_name / method_name / f"seed_{seed:03d}"
    return (run_dir / "metrics.json").exists()


def experiment_name(config_path: str) -> str:
    with (ROOT / config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config["output"]["experiment_name"]


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def train(config_path: str, output_root: str, method_name: str, seed: int, overrides: list[str]) -> None:
    exp_name = experiment_name(config_path)
    if done(output_root, exp_name, method_name, seed):
        return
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
        f"output.root={output_root}",
        "--set",
        f"output.method_name={method_name}",
    ]
    for override in overrides:
        cmd.extend(["--set", override])
    run(cmd)


def table3(seeds: list[int]) -> None:
    for steps in [20000, 40000]:
        for nr in [14, 26]:
            output_root = f"artifacts_table3/e{steps}_nr{nr:03d}"
            for seed in seeds:
                train("configs/poisson_1d.yaml", output_root, "fixed", seed, [f"train.steps={steps}", f"problem.num_residual={nr}"])
                train("configs/poisson_1d.yaml", output_root, "random_r", seed, [f"train.steps={steps}", f"problem.num_residual={nr}", "sampler.name=random_r"])
                train("configs/poisson_1d.yaml", output_root, "ha", seed, [f"train.steps={steps}", f"problem.num_residual={nr}", "sampler.name=ha"])
                for k, c in [(1, 1), (1, 2), (2, 1), (2, 2)]:
                    train(
                        "configs/poisson_1d.yaml",
                        output_root,
                        f"rad_k{k}_c{c}",
                        seed,
                        [f"train.steps={steps}", f"problem.num_residual={nr}", "sampler.name=rad", f"sampler.rad_k={k}", f"sampler.rad_c={c}"],
                    )


def table4(seeds: list[int]) -> None:
    for nr in [200, 400, 600, 800]:
        output_root = f"artifacts_table4/nr_{nr:03d}"
        for seed in seeds:
            train("configs/poisson_2d.yaml", output_root, "fixed", seed, [f"problem.num_residual={nr}"])
            train("configs/poisson_2d.yaml", output_root, "random_r", seed, [f"problem.num_residual={nr}", "sampler.name=random_r"])
            train("configs/poisson_2d.yaml", output_root, "ha", seed, [f"problem.num_residual={nr}", "sampler.name=ha"])
            for k, c in [(1, 1), (1, 2), (2, 1), (2, 2)]:
                train(
                    "configs/poisson_2d.yaml",
                    output_root,
                    f"rad_k{k}_c{c}",
                    seed,
                    [f"problem.num_residual={nr}", "sampler.name=rad", f"sampler.rad_k={k}", f"sampler.rad_c={c}"],
                )


def table5(seeds: list[int]) -> None:
    for nr in [1000, 1500, 2000, 2500, 3000, 4000, 5000]:
        output_root = f"artifacts_table5/nr_{nr:04d}"
        for seed in seeds:
            train("configs/burgers.yaml", output_root, "fixed", seed, [f"problem.num_residual={nr}"])
            train("configs/burgers.yaml", output_root, "random_r", seed, [f"problem.num_residual={nr}", "sampler.name=random_r"])
            train("configs/burgers.yaml", output_root, "ha", seed, [f"problem.num_residual={nr}", "sampler.name=ha"])
            train("configs/burgers.yaml", output_root, "rad_k1_c1", seed, [f"problem.num_residual={nr}", "sampler.name=rad", "sampler.rad_k=1", "sampler.rad_c=1"])


def table7(seeds: list[int]) -> None:
    for seed in seeds:
        for output_root, config_path, nr, methods in [
            ("artifacts_table7_poisson1d", "configs/poisson_1d.yaml", 26, [("fixed", []), ("random_r", ["sampler.name=random_r"]), ("rad_k1_c1", ["sampler.name=rad", "sampler.rad_k=1", "sampler.rad_c=1"]), ("ha", ["sampler.name=ha"])]),
            ("artifacts_table7_poisson2d", "configs/poisson_2d.yaml", 300, [("fixed", []), ("random_r", ["sampler.name=random_r"]), ("rad_k1_c1", ["sampler.name=rad", "sampler.rad_k=1", "sampler.rad_c=1"]), ("ha", ["sampler.name=ha"])]),
            ("artifacts_table7_burgers", "configs/burgers.yaml", 2500, [("fixed", []), ("random_r", ["sampler.name=random_r"]), ("rad_k1_c1", ["sampler.name=rad", "sampler.rad_k=1", "sampler.rad_c=1"]), ("ha", ["sampler.name=ha"])]),
        ]:
            for method_name, extra in methods:
                train(config_path, output_root, method_name, seed, [f"problem.num_residual={nr}", *extra])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run experiment grids for the paper tables.")
    parser.add_argument("table", choices=["table3", "table4", "table5", "table7", "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.table in {"table3", "all"}:
        table3(args.seeds)
    if args.table in {"table4", "all"}:
        table4(args.seeds)
    if args.table in {"table5", "all"}:
        table5(args.seeds)
    if args.table in {"table7", "all"}:
        table7(args.seeds)


if __name__ == "__main__":
    main()
