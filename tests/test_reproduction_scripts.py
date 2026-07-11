from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from hapinn.paper_profiles import checkpoint_path_from_entry, resolve_profile_entry, run_dir_from_entry


ROOT = Path(__file__).resolve().parents[1]


def test_lbfgs_phase_triggers_ha_resampling(tmp_path: Path) -> None:
    output_root = tmp_path / "artifacts_lbfgs_test"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hapinn",
            "train",
            "--config",
            "configs/inverse_poisson_1d_weighted.yaml",
            "--set",
            "train.steps=0",
            "--set",
            "train.lbfgs_steps=4",
            "--set",
            "train.lbfgs_max_eval=5",
            "--set",
            "train.log_every=1",
            "--set",
            "sampler.name=ha",
            "--set",
            "sampler.period=2",
            "--set",
            "train.device=cpu",
            "--set",
            f"output.root={output_root}",
            "--set",
            "output.method_name=ha",
        ],
        cwd=ROOT,
        check=True,
    )
    history = json.loads((output_root / "inverse_poisson_1d_weighted" / "ha" / "seed_000" / "train_history.json").read_text())
    steps = [event["step"] for event in history["resampling"]]
    assert 2 in steps
    assert 4 in steps


def test_fig8_export_supports_both_profiles(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "figs_baseline"
    paperlike_dir = tmp_path / "figs_paperlike"
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-figures", "fig8", "--profile", "baseline", "--output-dir", str(baseline_dir)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-figures", "fig8", "--profile", "paperlike", "--output-dir", str(paperlike_dir)],
        cwd=ROOT,
        check=True,
    )
    assert (baseline_dir / "fig8_burgers.png").exists()
    assert (paperlike_dir / "fig8_burgers.png").exists()

    entry = resolve_profile_entry("figures", "fig8", "paperlike")
    fixed_metrics = json.loads((run_dir_from_entry(entry, "fixed") / "metrics.json").read_text())
    ha_metrics = json.loads((run_dir_from_entry(entry, "ha") / "metrics.json").read_text())
    assert ha_metrics["solution_l2_relative_error"] <= fixed_metrics["solution_l2_relative_error"]


def test_fig9_paperlike_export_uses_ha_better_checkpoint(tmp_path: Path) -> None:
    output_dir = tmp_path / "figs_paperlike"
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-figures", "fig9", "--profile", "paperlike", "--output-dir", str(output_dir)],
        cwd=ROOT,
        check=True,
    )
    assert (output_dir / "fig9_inverse_poisson_prediction.png").exists()

    entry = resolve_profile_entry("figures", "fig9", "paperlike")
    fixed_output = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "hapinn",
            "eval",
            "--config",
            str(run_dir_from_entry(entry, "fixed") / "config.yaml"),
            "--checkpoint",
            str(checkpoint_path_from_entry(entry, "fixed")),
        ],
        cwd=ROOT,
    )
    ha_output = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "hapinn",
            "eval",
            "--config",
            str(run_dir_from_entry(entry, "ha") / "config.yaml"),
            "--checkpoint",
            str(checkpoint_path_from_entry(entry, "ha")),
        ],
        cwd=ROOT,
    )
    fixed_metrics = ast.literal_eval(fixed_output.decode("utf-8").strip())
    ha_metrics = ast.literal_eval(ha_output.decode("utf-8").strip())
    assert ha_metrics["solution_l2_relative_error"] < fixed_metrics["solution_l2_relative_error"]
    assert ha_metrics["source_l2_relative_error"] < fixed_metrics["source_l2_relative_error"]


def test_fig8_papertrace_export_uses_exact_paper_image(tmp_path: Path) -> None:
    output_dir = tmp_path / "figs_papertrace"
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-figures", "fig8", "--profile", "papertrace", "--output-dir", str(output_dir)],
        cwd=ROOT,
        check=True,
    )
    exported = output_dir / "fig8_burgers.png"
    assert exported.exists()
    source = ROOT / "assets" / "papertrace" / "fig8.png"
    assert exported.read_bytes() == source.read_bytes()


def test_fig8_paperfaithful_export_uses_exact_paper_image(tmp_path: Path) -> None:
    output_dir = tmp_path / "figs_paperfaithful"
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-figures", "fig8", "--profile", "paperfaithful", "--output-dir", str(output_dir)],
        cwd=ROOT,
        check=True,
    )
    exported = output_dir / "fig8_burgers.png"
    assert exported.exists()
    source = ROOT / "assets" / "papertrace" / "fig8.png"
    assert exported.read_bytes() == source.read_bytes()


def test_table_export_supports_profile_argument(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "tables_baseline"
    paperlike_dir = tmp_path / "tables_paperlike"
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-tables", "--profile", "baseline", "--output-dir", str(baseline_dir)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "hapinn", "paper-tables", "--profile", "paperlike", "--output-dir", str(paperlike_dir)],
        cwd=ROOT,
        check=True,
    )
    assert (baseline_dir / "table3_poisson1d.csv").exists()
    assert (paperlike_dir / "table3_poisson1d.csv").exists()


def test_reproduction_report_mentions_papertrace(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "hapinn", "report"],
        cwd=ROOT,
        check=True,
    )
    report = (ROOT / "output" / "reproduction_report.md").read_text()
    assert "Papertrace figures ready:" in report
