from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


REQUIRED_SECTIONS = ("problem", "model", "sampler", "train", "eval", "output")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and guarantee the top-level sections exist."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Config at {config_path} must deserialize to a mapping.")
    for section in REQUIRED_SECTIONS:
        config.setdefault(section, {})
    return config


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def parse_override(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ValueError(f"Override '{raw}' must have the form dotted.key=value.")
    key, value = raw.split("=", 1)
    return key, yaml.safe_load(value)


def set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            target[part] = {}
        target = target[part]
    target[parts[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    updated = deepcopy(config)
    for raw in overrides or []:
        key, value = parse_override(raw)
        set_dotted(updated, key, value)
    return updated


def apply_defaults(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    # Model defaults only control network construction; the actual modules are
    # instantiated later in hapinn.models.build_system.
    cfg["model"].setdefault("activation", "tanh")
    cfg["model"].setdefault("use_feature_embedding", False)
    cfg["model"].setdefault("fourier_dim", 8)
    cfg["model"].setdefault("taylor_order", 3)

    # Sampler defaults define the knobs consumed by hapinn.samplers.
    cfg["sampler"].setdefault("name", "fixed")
    cfg["sampler"].setdefault("period", 50)
    cfg["sampler"].setdefault("rad_k", 1.0)
    cfg["sampler"].setdefault("rad_c", 1.0)
    cfg["sampler"].setdefault("dense_multiplier", 100)
    cfg["sampler"].setdefault("dense_cap", 100000)
    cfg["sampler"].setdefault("candidate_multiplier", 1.0)
    cfg["sampler"].setdefault("candidate_source", "fresh")
    cfg["sampler"].setdefault("adaptive_top_fraction", 0.5)

    cfg["train"].setdefault("steps", 20000)
    cfg["train"].setdefault("lr", 1e-3)
    cfg["train"].setdefault("lbfgs_steps", 0)
    cfg["train"].setdefault("lbfgs_lr", 1.0)
    cfg["train"].setdefault("lbfgs_history_size", 50)
    cfg["train"].setdefault("lbfgs_max_eval", 25)
    cfg["train"].setdefault("seed", 0)
    cfg["train"].setdefault("device", "auto")
    cfg["train"].setdefault("log_every", 500)
    cfg["train"].setdefault("save_every", 5000)
    cfg["train"].setdefault("track_eval_error", False)
    cfg["train"].setdefault("resample_snapshot_steps", [])
    cfg["train"].setdefault("weights", {})
    cfg["train"]["weights"].setdefault("residual", 1.0)
    cfg["train"]["weights"].setdefault("boundary", 1.0)
    cfg["train"]["weights"].setdefault("initial", 1.0)
    cfg["train"]["weights"].setdefault("observation", 1.0)

    cfg["eval"].setdefault("grid_size", 128)

    # output.method_name controls the artifact folder name. When running sweeps,
    # scripts often override it together with sampler.name.
    cfg["output"].setdefault("root", "artifacts")
    cfg["output"].setdefault("experiment_name", cfg["problem"].get("name", "experiment"))
    cfg["output"].setdefault("method_name", cfg["sampler"].get("name", "fixed"))
    return cfg
