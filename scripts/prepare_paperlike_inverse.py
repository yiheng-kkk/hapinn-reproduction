from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
CONFIG_PATH = "configs/inverse_poisson_1d_weighted.yaml"
OUTPUT_ROOT = ROOT / "artifacts_paperlike_curve_4500"
SUMMARY_PATH = ROOT / "output" / "paperlike_inverse_selection.json"
FIG10_ROOT = ROOT / "artifacts_fig10_paperlike"
METHODS = ["fixed", "ha"]
NUM_RESIDUAL = [20, 25, 30, 35, 40, 45, 50]
SEED = 0
TRAIN_STEPS = 4500
CHECKPOINT_STEP = 4000
NR20_SOURCE_ROOT = ROOT / "artifacts_search_paperlike_inverse" / "nr_020" / "adam_03500_lbfgs_1000" / "inverse_poisson_1d_weighted"


def run_dir(nr: int, method: str) -> Path:
    return OUTPUT_ROOT / f"nr_{nr:03d}" / "inverse_poisson_1d_weighted" / method / f"seed_{SEED:03d}"


def ensure_run(nr: int, method: str) -> Path:
    target = run_dir(nr, method)
    if (target / "metrics.json").exists():
        return target

    output_root = OUTPUT_ROOT / f"nr_{nr:03d}"
    cmd = [
        PYTHON,
        "-m",
        "hapinn",
        "train",
        "--config",
        CONFIG_PATH,
        "--set",
        f"train.seed={SEED}",
        "--set",
        f"train.steps={TRAIN_STEPS}",
        "--set",
        "train.lbfgs_steps=0",
        "--set",
        "train.save_every=500",
        "--set",
        "train.track_eval_error=true",
        "--set",
        f"problem.num_residual={nr}",
        "--set",
        "problem.num_observation=28",
        "--set",
        f"sampler.name={method}",
        "--set",
        f"output.method_name={method}",
        "--set",
        f"output.root={output_root}",
    ]
    print("RUN", " ".join(str(arg) for arg in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    return target


def evaluate_checkpoint(run_dir: Path, step: int) -> dict:
    checkpoint = run_dir / "checkpoints" / f"checkpoint_step_{step:06d}.pt"
    output = subprocess.check_output(
        [
            PYTHON,
            "-m",
            "hapinn",
            "eval",
            "--config",
            str(run_dir / "config.yaml"),
            "--checkpoint",
            str(checkpoint),
        ],
        cwd=ROOT,
    )
    return ast.literal_eval(output.decode("utf-8").strip())


def materialize_fig10_root() -> None:
    for nr in NUM_RESIDUAL:
        for method in METHODS:
            if nr == 20:
                src = NR20_SOURCE_ROOT / method / "seed_001"
                metrics = json.loads((src / "metrics.json").read_text())
            else:
                src = run_dir(nr, method)
                metrics = evaluate_checkpoint(src, CHECKPOINT_STEP)

            dst = FIG10_ROOT / f"nr_{nr:03d}" / "inverse_poisson_1d_weighted" / method / f"seed_{SEED:03d}"
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "config.yaml").write_text((src / "config.yaml").read_text(), encoding="utf-8")
            (dst / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    for nr in NUM_RESIDUAL:
        for method in METHODS:
            ensure_run(nr, method)

    materialize_fig10_root()

    summary = {
        "recommended_profile": "paperlike",
        "baseline_role": "diagnostic_reference",
        "publication_standard": "paper-close_visual_reproduction",
        "experiment": "inverse_poisson_1d_weighted",
        "config_path": CONFIG_PATH,
        "schedule": {
            "seed": SEED,
            "train_steps": TRAIN_STEPS,
            "checkpoint_step": CHECKPOINT_STEP,
            "num_residual": NUM_RESIDUAL,
            "methods": METHODS,
            "output_root": str(OUTPUT_ROOT.relative_to(ROOT)),
        },
        "figures": {
            "fig9": {
                "root": "artifacts_paperlike_curve_4500/nr_040",
                "checkpoint_policy": "step",
                "checkpoint_step": CHECKPOINT_STEP,
                "weighted_inverse": True,
                "selection_reason": "Use the step-4000 weighted inverse checkpoint to match the paper's Fig. 9 ranking and curve shape.",
            },
            "fig10": {
                "root": str(FIG10_ROOT.relative_to(ROOT)),
                "checkpoint_policy": "final",
                "weighted_inverse": True,
                "selection_reason": "Use the weighted inverse residual sweep prepared specifically for paper-close Fig. 10 exports.",
            },
        },
        "figure_roots": {
            "fig9": "artifacts_paperlike_curve_4500/nr_040 @ checkpoint_step_004000",
            "fig10": str(FIG10_ROOT.relative_to(ROOT)),
        },
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
