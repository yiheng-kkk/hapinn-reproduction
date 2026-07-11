from __future__ import annotations

import json
import sys
from pathlib import Path

from hapinn.utils import confidence_interval


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts")
    rows = []
    for metrics_path in root.glob("*/*/seed_*/metrics.json"):
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        experiment = metrics_path.parents[2].name
        method = metrics_path.parents[1].name
        rows.append((experiment, method, metrics))

    grouped: dict[tuple[str, str], list[dict]] = {}
    for experiment, method, metrics in rows:
        grouped.setdefault((experiment, method), []).append(metrics)

    for (experiment, method), metrics_list in sorted(grouped.items()):
        solution_errors = [entry["solution_l2_relative_error"] for entry in metrics_list]
        mean, ci = confidence_interval(solution_errors)
        print(f"{experiment:20s} {method:12s} solution={mean:.6e} +/- {ci:.6e}")
        extra_keys = sorted(k for k in metrics_list[0] if k.endswith("_l2_relative_error") and k != "solution_l2_relative_error")
        for key in extra_keys:
            values = [entry[key] for entry in metrics_list]
            mean, ci = confidence_interval(values)
            print(f"{'':20s} {'':12s} {key}={mean:.6e} +/- {ci:.6e}")


if __name__ == "__main__":
    main()
