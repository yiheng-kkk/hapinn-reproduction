from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hapinn.paper_profiles import resolve_profile_entry

def parse_args() -> object:
    import argparse

    parser = argparse.ArgumentParser(description="Export paper tables from reproduction artifacts.")
    parser.add_argument("--profile", choices=["baseline", "paperlike"], default="baseline")
    parser.add_argument("--output-dir", default="output/tables")
    return parser.parse_args()


def format_mean_std(values: list[float]) -> str:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return ""
    return f"{arr.mean() * 100:.2f}% ± {arr.std(ddof=0) * 100:.2f}%"


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def collect_metric_values(root: Path, experiment: str, method_name: str, metric_key: str) -> list[float]:
    values = []
    for metrics_path in root.glob(f"**/{experiment}/{method_name}/seed_*/metrics.json"):
        metrics = json.loads(metrics_path.read_text())
        if metric_key in metrics:
            values.append(float(metrics[metric_key]))
    return values


def table3_poisson1d(profile: str, output_dir: Path) -> None:
    entry = resolve_profile_entry("tables", "table3", profile)
    rows = []
    for steps in [20000, 40000]:
        for nr in [14, 26]:
            root = ROOT / f"{entry['root_prefix']}/e{steps}_nr{nr:03d}"
            rows.append(
                [
                    str(steps),
                    str(nr),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "fixed", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "random_r", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "rad_k1_c1", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "rad_k1_c2", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "rad_k2_c1", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "rad_k2_c2", "solution_l2_relative_error")),
                    format_mean_std(collect_metric_values(root, "poisson_1d", "ha", "solution_l2_relative_error")),
                ]
            )
    write_csv(
        output_dir / "table3_poisson1d.csv",
        ["epochs", "Nr", "PINN", "Random-R", "RAD k1 c1", "RAD k1 c2", "RAD k2 c1", "RAD k2 c2", "HA"],
        rows,
    )


def table4_poisson2d(profile: str, output_dir: Path) -> None:
    entry = resolve_profile_entry("tables", "table4", profile)
    rows = []
    for nr in [200, 400, 600, 800]:
        root = ROOT / f"{entry['root_prefix']}/nr_{nr:03d}"
        rows.append(
            [
                str(nr),
                format_mean_std(collect_metric_values(root, "poisson_2d", "fixed", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "random_r", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "rad_k1_c1", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "rad_k1_c2", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "rad_k2_c1", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "rad_k2_c2", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "poisson_2d", "ha", "solution_l2_relative_error")),
            ]
        )
    write_csv(
        output_dir / "table4_poisson2d.csv",
        ["Nr", "PINN", "Random-R", "RAD k1 c1", "RAD k1 c2", "RAD k2 c1", "RAD k2 c2", "HA"],
        rows,
    )


def table5_burgers(profile: str, output_dir: Path) -> None:
    entry = resolve_profile_entry("tables", "table5", profile)
    rows = []
    for nr in [1000, 1500, 2000, 2500, 3000, 4000, 5000]:
        root = ROOT / f"{entry['root_prefix']}/nr_{nr:04d}"
        rows.append(
            [
                str(nr),
                format_mean_std(collect_metric_values(root, "burgers", "fixed", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "burgers", "random_r", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "burgers", "rad_k1_c1", "solution_l2_relative_error")),
                format_mean_std(collect_metric_values(root, "burgers", "ha", "solution_l2_relative_error")),
            ]
        )
    write_csv(output_dir / "table5_burgers.csv", ["Nr", "PINN", "Random-R", "RAD", "HA"], rows)


def table7_relative_time(profile: str, output_dir: Path) -> None:
    entry = resolve_profile_entry("tables", "table7", profile)
    rows = []
    specs = [
        (entry["root_map"]["poisson_1d"], "poisson_1d", "fixed"),
        (entry["root_map"]["poisson_1d"], "poisson_1d", "random_r"),
        (entry["root_map"]["poisson_1d"], "poisson_1d", "rad_k1_c1"),
        (entry["root_map"]["poisson_1d"], "poisson_1d", "ha"),
        (entry["root_map"]["poisson_2d"], "poisson_2d", "fixed"),
        (entry["root_map"]["poisson_2d"], "poisson_2d", "random_r"),
        (entry["root_map"]["poisson_2d"], "poisson_2d", "rad_k1_c1"),
        (entry["root_map"]["poisson_2d"], "poisson_2d", "ha"),
        (entry["root_map"]["burgers"], "burgers", "fixed"),
        (entry["root_map"]["burgers"], "burgers", "random_r"),
        (entry["root_map"]["burgers"], "burgers", "rad_k1_c1"),
        (entry["root_map"]["burgers"], "burgers", "ha"),
    ]
    grouped: dict[str, dict[str, float]] = {}
    for root_name, experiment, method in specs:
        metrics_path = ROOT / root_name / experiment / method / "seed_000" / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        grouped.setdefault(experiment, {})[method] = metrics.get("wall_time_sec", 0.0)
    for experiment, methods in grouped.items():
        baseline = methods.get("fixed", 0.0)
        for method, wall_time in sorted(methods.items()):
            relative = wall_time / baseline if baseline else 0.0
            rows.append([experiment, method, f"{wall_time:.3f}", f"{relative:.3f}"])
    write_csv(output_dir / "table7_relative_time.csv", ["experiment", "method", "wall_time_sec", "relative_to_fixed"], rows)


def main() -> None:
    args = parse_args()
    output_dir = ROOT / args.output_dir
    table3_poisson1d(args.profile, output_dir)
    table4_poisson2d(args.profile, output_dir)
    table5_burgers(args.profile, output_dir)
    table7_relative_time(args.profile, output_dir)


if __name__ == "__main__":
    main()
