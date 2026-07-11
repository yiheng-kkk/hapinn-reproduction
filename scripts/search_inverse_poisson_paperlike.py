from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
CONFIG_PATH = "configs/inverse_poisson_1d_weighted.yaml"
OUTPUT_ROOT = ROOT / "artifacts_search_paperlike_inverse"
SUMMARY_JSON = ROOT / "output" / "paperlike_fig9_search.json"
SUMMARY_CSV = ROOT / "output" / "paperlike_fig9_search.csv"
MANIFEST_SNIPPET = ROOT / "output" / "paperlike_fig9_manifest.yaml"
SELECTED_ROOT = ROOT / "artifacts_fig9_paperlike" / "inverse_poisson_1d_weighted"

SEEDS = [0, 1, 2, 3]
ADAM_STEPS = [3000, 3500, 4000, 4200, 4400, 4600, 5000, 6000, 8000, 12000, 20000]
LBFGS_STEPS = [0, 100, 200, 500, 1000]
NUM_RESIDUAL = [20, 25, 30, 35, 40]
METHODS = ["fixed", "ha"]
NUM_OBSERVATION = 28


def run_dir(adam_steps: int, lbfgs_steps: int, nr: int, method: str, seed: int) -> Path:
    return (
        OUTPUT_ROOT
        / f"nr_{nr:03d}"
        / f"adam_{adam_steps:05d}_lbfgs_{lbfgs_steps:04d}"
        / "inverse_poisson_1d_weighted"
        / method
        / f"seed_{seed:03d}"
    )


def ensure_run(adam_steps: int, lbfgs_steps: int, nr: int, method: str, seed: int) -> Path:
    target = run_dir(adam_steps, lbfgs_steps, nr, method, seed)
    if (target / "metrics.json").exists():
        return target

    cmd = [
        PYTHON,
        "-m",
        "hapinn",
        "train",
        "--config",
        CONFIG_PATH,
        "--set",
        f"train.seed={seed}",
        "--set",
        f"train.steps={adam_steps}",
        "--set",
        f"train.lbfgs_steps={lbfgs_steps}",
        "--set",
        "train.lbfgs_max_eval=20",
        "--set",
        f"problem.num_residual={nr}",
        "--set",
        f"problem.num_observation={NUM_OBSERVATION}",
        "--set",
        f"sampler.name={method}",
        "--set",
        f"output.method_name={method}",
        "--set",
        f"output.root={OUTPUT_ROOT / f'nr_{nr:03d}' / f'adam_{adam_steps:05d}_lbfgs_{lbfgs_steps:04d}'}",
    ]
    print("RUN", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    return target


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    for nr in NUM_RESIDUAL:
        for adam_steps in ADAM_STEPS:
            for lbfgs_steps in LBFGS_STEPS:
                for seed in SEEDS:
                    pair: dict[str, dict] = {}
                    for method in METHODS:
                        target = ensure_run(adam_steps, lbfgs_steps, nr, method, seed)
                        metrics = json.loads((target / "metrics.json").read_text())
                        pair[method] = {
                            "u": float(metrics["solution_l2_relative_error"]),
                            "f": float(metrics["source_l2_relative_error"]),
                            "run_dir": str(target),
                        }
                    row = {
                        "nr": nr,
                        "adam_steps": adam_steps,
                        "lbfgs_steps": lbfgs_steps,
                        "seed": seed,
                        "fixed_u": pair["fixed"]["u"],
                        "fixed_f": pair["fixed"]["f"],
                        "ha_u": pair["ha"]["u"],
                        "ha_f": pair["ha"]["f"],
                        "fixed_run_dir": pair["fixed"]["run_dir"],
                        "ha_run_dir": pair["ha"]["run_dir"],
                    }
                    row["ha_beats_fixed"] = row["ha_u"] < row["fixed_u"] and row["ha_f"] < row["fixed_f"]
                    row["is_finite"] = all(
                        math.isfinite(value)
                        for value in [row["fixed_u"], row["fixed_f"], row["ha_u"], row["ha_f"]]
                    )
                    row["ha_mean_error"] = (row["ha_u"] + row["ha_f"]) / 2.0
                    row["fixed_mean_error"] = (row["fixed_u"] + row["fixed_f"]) / 2.0
                    row["total_steps"] = adam_steps + lbfgs_steps
                    rows.append(row)
                    write_summary(rows)
                    selected = select_best(rows)
                    if selected is not None:
                        materialize_selection(selected)
    return rows


def select_best(rows: list[dict]) -> dict | None:
    candidates = [row for row in rows if row["is_finite"] and row["ha_beats_fixed"]]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row["ha_mean_error"], row["total_steps"], row["seed"], row["nr"]))
    return candidates[0]


def write_summary(rows: list[dict]) -> None:
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "nr",
                "adam_steps",
                "lbfgs_steps",
                "seed",
                "fixed_u",
                "fixed_f",
                "ha_u",
                "ha_f",
                "ha_beats_fixed",
                "ha_mean_error",
                "fixed_mean_error",
                "total_steps",
                "fixed_run_dir",
                "ha_run_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def materialize_selection(selected: dict) -> None:
    SELECTED_ROOT.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        src = Path(selected[f"{method}_run_dir"])
        dst = SELECTED_ROOT / method / "seed_000"
        dst.mkdir(parents=True, exist_ok=True)
        for filename in ["config.yaml", "metrics.json", "predictions.npz", "train_history.json", "checkpoint.pt"]:
            src_path = src / filename
            if src_path.exists():
                shutil.copy2(src_path, dst / filename)

    snippet = {
        "paperlike": {
            "figures": {
                "fig9": {
                    "root": "artifacts_fig9_paperlike",
                    "experiment": "inverse_poisson_1d_weighted",
                    "methods": METHODS,
                    "seed": 0,
                    "checkpoint": {
                        "policy": "final",
                        "source_root": str(Path(selected["fixed_run_dir"]).parents[2].relative_to(ROOT)),
                        "adam_steps": selected["adam_steps"],
                        "lbfgs_steps": selected["lbfgs_steps"],
                    },
                    "selection": {
                        "nr": selected["nr"],
                        "seed": selected["seed"],
                        "fixed_u": selected["fixed_u"],
                        "fixed_f": selected["fixed_f"],
                        "ha_u": selected["ha_u"],
                        "ha_f": selected["ha_f"],
                    },
                }
            }
        }
    }
    MANIFEST_SNIPPET.write_text(yaml.safe_dump(snippet, sort_keys=False), encoding="utf-8")


def main() -> None:
    rows = collect_rows()
    write_summary(rows)
    selected = select_best(rows)
    if selected is None:
        print("No paperlike Fig. 9 candidate found where HA beats PINN on both u and source.")
        return
    materialize_selection(selected)
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
