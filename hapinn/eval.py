from __future__ import annotations

import argparse
from pathlib import Path

from hapinn.config import apply_defaults, apply_overrides, load_config
from hapinn.utils import resolve_device, save_json
from hapinn.workflow import evaluate_system, load_system_from_checkpoint, save_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved HA-PINN checkpoint.")
    parser.add_argument("--config", required=True, help="Path to the config YAML.")
    parser.add_argument("--checkpoint", required=True, help="Path to the checkpoint file.")
    parser.add_argument("--set", action="append", default=[], help="Override config entries with dotted.key=value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_defaults(apply_overrides(load_config(args.config), args.set))
    device = resolve_device(config["train"].get("device", "auto"))
    problem, system, checkpoint = load_system_from_checkpoint(config, args.checkpoint, device)
    evaluation = evaluate_system(problem, system, config, device)

    metrics = {
        **evaluation["metrics"],
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "device": str(device),
    }

    run_dir = Path(args.checkpoint).parent
    save_predictions(run_dir, evaluation)
    save_json(run_dir / "metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
