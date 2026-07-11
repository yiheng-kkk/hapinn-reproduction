from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILES_PATH = ROOT / "configs" / "paper_reproduction_profiles.yaml"


def load_paper_profiles(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_method_entry(entry: dict[str, Any], method: str) -> dict[str, Any]:
    override = (entry.get("method_overrides") or {}).get(method, {})
    if not override:
        return deepcopy(entry)
    return _deep_merge(entry, override)


def resolve_profile_entry(
    kind: str,
    name: str,
    profile: str = "baseline",
    path: str | Path | None = None,
) -> dict[str, Any]:
    profiles = load_paper_profiles(path)
    metadata = profiles.get("metadata", {})
    profile_aliases = metadata.get("profile_aliases", {})
    requested_profile = profile
    profile = profile_aliases.get(profile, profile)
    if "baseline" not in profiles:
        raise KeyError("Missing baseline paper reproduction profile.")

    baseline_section = profiles["baseline"].get(kind, {})
    if name not in baseline_section:
        raise KeyError(f"Missing baseline entry for {kind}.{name}.")
    entry = deepcopy(baseline_section[name])
    entry["profile"] = requested_profile if requested_profile == "baseline" else "baseline"
    entry["resolved_profile"] = "baseline"

    if profile == "baseline":
        return entry

    if profile not in profiles:
        raise KeyError(f"Unknown paper reproduction profile '{profile}'.")
    override = profiles[profile].get(kind, {}).get(name, {})
    resolved = _deep_merge(entry, override)
    resolved["profile"] = requested_profile
    resolved["resolved_profile"] = profile
    return resolved


def run_dir_from_entry(entry: dict[str, Any], method: str) -> Path:
    resolved = _resolve_method_entry(entry, method)
    root = resolved["root"]
    experiment = resolved["experiment"]
    seed = int(resolved.get("seed", 0))
    method_name = resolved.get("method_name") or resolved.get("method_aliases", {}).get(method, method)
    return ROOT / root / experiment / method_name / f"seed_{seed:03d}"


def checkpoint_path_from_entry(entry: dict[str, Any], method: str) -> Path:
    resolved = _resolve_method_entry(entry, method)
    run_dir = run_dir_from_entry(entry, method)
    checkpoint = resolved.get("checkpoint", {})
    policy = checkpoint.get("policy", "final")
    if policy == "final":
        return run_dir / "checkpoint.pt"
    if policy == "step":
        step = int(checkpoint["step"])
        return run_dir / "checkpoints" / f"checkpoint_step_{step:06d}.pt"
    raise KeyError(f"Unsupported checkpoint policy '{policy}'.")
