from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str = "auto") -> torch.device:
    preferred = preference.lower()
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Config requested MPS but it is unavailable.")
    if preferred == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("Config requested CUDA but it is unavailable.")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def to_tensor(array: np.ndarray, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(array, dtype=torch.float32, device=device)
    tensor.requires_grad_(requires_grad)
    return tensor


def relative_l2_error(pred: np.ndarray, truth: np.ndarray) -> float:
    numerator = np.linalg.norm(pred.reshape(-1) - truth.reshape(-1))
    denominator = np.linalg.norm(truth.reshape(-1))
    if denominator == 0.0:
        return float(numerator)
    return float(numerator / denominator)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    def _default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, torch.device):
            return str(value)
        raise TypeError(f"Unsupported JSON value: {type(value)!r}")

    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_default)


def confidence_interval(values: list[float] | np.ndarray) -> tuple[float, float]:
    samples = np.asarray(values, dtype=float)
    if samples.size == 0:
        return math.nan, math.nan
    mean = float(samples.mean())
    if samples.size == 1:
        return mean, 0.0
    stderr = samples.std(ddof=1) / math.sqrt(samples.size)
    return mean, float(1.96 * stderr)
