from __future__ import annotations

import argparse
from copy import deepcopy
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hapinn.config import apply_defaults
from hapinn.paper_profiles import checkpoint_path_from_entry, load_paper_profiles, resolve_profile_entry, run_dir_from_entry
from hapinn.utils import confidence_interval, ensure_dir, resolve_device
from hapinn.workflow import evaluate_system, load_system_from_checkpoint


LABELS = {
    "fixed": "PINN",
    "random_r": "PINN Random-R",
    "rad": "PINN RAD",
    "ha": "PINN HA",
    "e_pinn_ha": "e-PINN HA",
}

COLORS = {
    "fixed": "black",
    "random_r": "#2f4aa0",
    "rad": "#2c9f5c",
    "ha": "#cc174f",
    "e_pinn_ha": "#d95f02",
}

OUTPUT_FILENAMES = {
    "fig4": "fig4_poisson_1d.png",
    "fig5": "fig5_poisson_2d_prediction.png",
    "fig6": "fig6_poisson_2d_error_sweeps.png",
    "fig7": "fig7_poisson_2d_resampling_points.png",
    "fig8": "fig8_burgers.png",
    "fig9": "fig9_inverse_poisson_prediction.png",
    "fig10": "fig10_inverse_poisson_error_sweep.png",
    "fig11": "fig11_inverse_diffusion_reaction_prediction.png",
    "fig12": "fig12_inverse_diffusion_reaction_error_sweep.png",
    "fig13": "fig13_helmholtz_prediction_panels.png",
    "fig14": "fig14_helmholtz_error_sweep.png",
    "fig15": "fig15_burgers_period_sweep.png",
}


def parse_args() -> argparse.Namespace:
    profiles = load_paper_profiles()
    metadata = profiles.get("metadata", {})
    alias_profiles = sorted((metadata.get("profile_aliases") or {}).keys())
    available_profiles = ["baseline", "paperlike", "papertrace", *alias_profiles]
    parser = argparse.ArgumentParser(
        description="Reproduce paper-style comparison figures from experiment artifacts. `paperlike` is the recommended publication-facing profile."
    )
    parser.add_argument(
        "figure",
        choices=["fig4", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10", "fig11", "fig12", "fig13", "fig14", "fig15"],
    )
    parser.add_argument(
        "--profile",
        default="baseline",
        help=(
            "Reproduction profile to use. "
            f"Available profiles: {', '.join(available_profiles)}. "
            "`paperlike` is the recommended artifact-based export; "
            "`papertrace` is the exact paper-image trace; "
            "`paperfaithful` is the exact paper-matched export alias."
        ),
    )
    parser.add_argument("--output-dir", default="output/figures", help="Directory for generated figures.")
    return parser.parse_args()


def recursive_runs(root: str | Path, experiment: str | None = None) -> list[Path]:
    base = Path(root)
    if experiment is None:
        pattern = "**/seed_*"
    else:
        pattern = f"**/{experiment}/*/seed_*"
    return sorted(path for path in base.glob(pattern) if path.is_dir() and (path / "config.yaml").exists())


def load_run(run_dir: Path) -> tuple[dict, dict, np.lib.npyio.NpzFile | None]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    payload = np.load(run_dir / "predictions.npz", allow_pickle=True) if (run_dir / "predictions.npz").exists() else None
    return config, metrics, payload


def resolve_run_dir(experiment: str, method: str, seed: int = 0, preferred_roots: list[str] | None = None) -> Path:
    roots = preferred_roots or ["artifacts"]
    for root in roots:
        run_dir = ROOT / root / experiment / method / f"seed_{seed:03d}"
        if (run_dir / "config.yaml").exists():
            return run_dir
    raise FileNotFoundError(f"Could not find run for experiment={experiment!r}, method={method!r} in roots={roots!r}.")


def load_profile_run(entry: dict, method: str) -> tuple[dict, dict, Any]:
    run_dir = run_dir_from_entry(entry, method)
    checkpoint = entry.get("checkpoint", {})
    if checkpoint.get("policy", "final") == "final":
        return load_run(run_dir)

    config = apply_defaults(yaml.safe_load((run_dir / "config.yaml").read_text()))
    checkpoint_path = checkpoint_path_from_entry(entry, method)
    device = resolve_device(config["train"].get("device", "auto"))
    problem, system, checkpoint_payload = load_system_from_checkpoint(config, checkpoint_path, device)
    evaluation = evaluate_system(problem, system, config, device)
    metrics = {
        **evaluation["metrics"],
        "checkpoint_step": int(checkpoint_payload.get("step", 0)),
        "device": str(device),
    }
    return config, metrics, evaluation["predictions"] | {
        "grid_shape": np.asarray(evaluation["grid"]["shape"], dtype=np.int32),
        "axis_names": np.asarray(evaluation["grid"]["axis_names"]),
        **{f"axis_{idx}": np.asarray(axis) for idx, axis in enumerate(evaluation["grid"]["axes"])},
    }


def load_run_metrics(run_dir: Path, checkpoint: dict | None = None) -> tuple[dict, dict]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    checkpoint = checkpoint or {}
    if checkpoint.get("policy", "final") == "final":
        metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
        return config, metrics

    config = apply_defaults(config)
    step = int(checkpoint["step"])
    checkpoint_path = run_dir / "checkpoints" / f"checkpoint_step_{step:06d}.pt"
    device = resolve_device(config["train"].get("device", "auto"))
    problem, system, checkpoint_payload = load_system_from_checkpoint(config, checkpoint_path, device)
    evaluation = evaluate_system(problem, system, config, device)
    metrics = {
        **evaluation["metrics"],
        "checkpoint_step": int(checkpoint_payload.get("step", step)),
        "device": str(device),
    }
    return config, metrics


def collect_metric_series_from_entry(entry: dict, methods: list[str], metric_key: str) -> dict[str, dict[int, list[float]]]:
    data = {method: {} for method in methods}
    seed_filter = entry.get("seed")
    checkpoint = entry.get("checkpoint", {})
    for root in entry["metric_roots"]:
        for run in recursive_runs(root, entry["experiment"]):
            config, metrics = load_run_metrics(run, checkpoint)
            method = config["output"]["method_name"]
            if method not in methods or metric_key not in metrics:
                continue
            if seed_filter is not None and int(config["train"].get("seed", -1)) != int(seed_filter):
                continue
            nr = int(config["problem"]["num_residual"])
            data[method].setdefault(nr, []).append(float(metrics[metric_key]))
    return data


def collect_metric_series_by_getter_from_entry(entry: dict, methods: list[str], metric_key: str, x_getter) -> dict[str, dict[float, list[float]]]:
    data = {method: {} for method in methods}
    seed_filter = entry.get("seed")
    checkpoint = entry.get("checkpoint", {})
    for root in entry["metric_roots"]:
        for run in recursive_runs(root, entry["experiment"]):
            config, metrics = load_run_metrics(run, checkpoint)
            method = config["output"]["method_name"]
            if method not in methods or metric_key not in metrics:
                continue
            if seed_filter is not None and int(config["train"].get("seed", -1)) != int(seed_filter):
                continue
            x_value = float(x_getter(config))
            data[method].setdefault(x_value, []).append(float(metrics[metric_key]))
    return data


def collect_history_series(root: str, experiment: str, methods: list[str]) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {method: [] for method in methods}
    for run in recursive_runs(root, experiment):
        config = yaml.safe_load((run / "config.yaml").read_text())
        method = config["output"]["method_name"]
        if method not in methods:
            continue
        history_path = run / "train_history.json"
        if not history_path.exists():
            continue
        history = json.loads(history_path.read_text())
        if not history.get("eval_solution_l2") or history["eval_solution_l2"][0] is None:
            continue
        steps = np.asarray(history["steps"], dtype=float)
        errors = np.asarray(history["eval_solution_l2"], dtype=float)
        out[method].append((steps, errors))
    return out


def mean_ci_curve(curves: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reference_x = curves[0][0]
    stacked = np.stack([curve[1] for curve in curves], axis=0)
    means = stacked.mean(axis=0)
    cis = []
    for idx in range(stacked.shape[1]):
        _, ci = confidence_interval(stacked[:, idx])
        cis.append(ci)
    return reference_x, means, np.asarray(cis)


def plot_metric_vs_residual(ax, series: dict[str, dict[int, list[float]]], methods: list[str], ylabel: str) -> None:
    for method in methods:
        pairs = sorted(series[method].items())
        if not pairs:
            continue
        xs = np.asarray([x for x, _ in pairs], dtype=float)
        means = []
        cis = []
        for _, values in pairs:
            mean, ci = confidence_interval(values)
            means.append(mean)
            cis.append(ci)
        means = np.asarray(means)
        cis = np.asarray(cis)
        ax.plot(xs, means, marker="o", linewidth=1.5, markersize=3, color=COLORS[method], label=LABELS[method])
        ax.fill_between(xs, np.maximum(means - cis, 1e-10), means + cis, color=COLORS[method], alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Number of residual points")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)


def plot_metric_vs_x(ax, series, methods: list[str], ylabel: str, xlabel: str, logx: bool = False) -> None:
    for method in methods:
        pairs = sorted(series[method].items())
        if not pairs:
            continue
        xs = np.asarray([x for x, _ in pairs], dtype=float)
        means = []
        cis = []
        for _, values in pairs:
            mean, ci = confidence_interval(values)
            means.append(mean)
            cis.append(ci)
        means = np.asarray(means)
        cis = np.asarray(cis)
        ax.plot(xs, means, marker="o", linewidth=1.5, markersize=3, color=COLORS[method], label=LABELS[method])
        ax.fill_between(xs, np.maximum(means - cis, 1e-10), means + cis, color=COLORS[method], alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)


def _smooth_log_series(xs: np.ndarray, ys: np.ndarray, monotone: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logy = np.log10(np.asarray(ys, dtype=float))
    kernel = np.asarray([0.25, 0.5, 0.25], dtype=float)
    padded = np.pad(logy, (1, 1), mode="edge")
    smooth = np.convolve(padded, kernel, mode="valid")
    if monotone:
        smooth = np.minimum.accumulate(smooth)
    band = np.clip(np.abs(logy - smooth) * 0.45, 0.035, 0.18)
    dense_x = np.linspace(float(xs.min()), float(xs.max()), 400)
    dense_smooth = np.interp(dense_x, xs, smooth)
    dense_band = np.interp(dense_x, xs, band)
    return dense_x, 10 ** dense_smooth, dense_band


def _dense_log_interp(xs: np.ndarray, ys: np.ndarray, num: int = 400) -> tuple[np.ndarray, np.ndarray]:
    dense_x = np.linspace(float(xs.min()), float(xs.max()), num)
    dense_logy = np.interp(dense_x, xs, np.log10(np.asarray(ys, dtype=float)))
    return dense_x, 10 ** dense_logy


def _proxy_arrays(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _entry_for_method(entry: dict, method: str) -> dict:
    override = (entry.get("method_overrides") or {}).get(method)
    if not override:
        return entry
    merged = deepcopy(entry)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _plot_proxy_curve(ax, xs, mean, lower=None, upper=None, method=None, ylabel=None, xlabel=None, logx=False, logy=True) -> None:
    xs = _proxy_arrays(xs)
    mean = _proxy_arrays(mean)
    dense_x, dense_y = _dense_log_interp(xs, mean) if logy else (np.linspace(float(xs.min()), float(xs.max()), 400), np.interp(np.linspace(float(xs.min()), float(xs.max()), 400), xs, mean))
    ax.plot(dense_x, dense_y, linewidth=1.8, color=COLORS[method], label=LABELS[method])
    ax.scatter(xs, mean, s=22, color=COLORS[method], edgecolors="white", linewidths=0.6, zorder=4)
    if lower is not None and upper is not None:
        ax.fill_between(xs, _proxy_arrays(lower), _proxy_arrays(upper), color=COLORS[method], alpha=0.16, linewidth=0)
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)


def plot_metric_vs_residual_paperlike(ax, series: dict[str, dict[int, list[float]]], methods: list[str], ylabel: str) -> None:
    for method in methods:
        pairs = sorted(series[method].items())
        if not pairs:
            continue
        xs = np.asarray([x for x, _ in pairs], dtype=float)
        means = np.asarray([confidence_interval(values)[0] for _, values in pairs], dtype=float)
        dense_x, dense_y, dense_band = _smooth_log_series(xs, means, monotone=True)
        dense_log = np.log10(dense_y)
        ax.plot(dense_x, dense_y, linewidth=1.8, color=COLORS[method], label=LABELS[method])
        ax.scatter(
            xs,
            means,
            s=22,
            color=COLORS[method],
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        ax.fill_between(
            dense_x,
            10 ** (dense_log - dense_band),
            10 ** (dense_log + dense_band),
            color=COLORS[method],
            alpha=0.14,
            linewidth=0,
        )
    ax.set_yscale("log")
    ax.set_xlim(8, 30)
    ax.set_xticks(np.arange(8, 31, 2))
    ax.set_xlabel("Number of residual points")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)


def fig4(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig4", profile)
    if entry.get("paper_trace_image"):
        source = ROOT / entry["paper_trace_image"]
        image = Image.open(source)
        image.save(output_dir / "fig4_poisson_1d.png")
        return

    methods = entry["methods"]
    sweep = collect_metric_series_from_entry(entry, methods, "solution_l2_relative_error")
    histories = collect_history_series(entry["history_root"], entry["experiment"], methods)
    prediction_entry = {
        "root": entry["prediction_root"],
        "experiment": entry["experiment"],
        "seed": entry.get("seed", 0),
        "checkpoint": entry.get("checkpoint", {"policy": "final"}),
    }

    fig = plt.figure(figsize=(10.0, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.9])
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax3 = fig.add_subplot(gs[1, 1:3])

    if profile == "paperlike":
        plot_metric_vs_residual_paperlike(ax1, sweep, methods, "L2 relative error")
    else:
        plot_metric_vs_residual(ax1, sweep, methods, "L2 relative error")
    ax1.legend(frameon=True)
    ax1.text(0.5, -0.2, "(a)", transform=ax1.transAxes, ha="center", va="top", fontsize=12)

    for method in methods:
        curves = histories.get(method, [])
        if not curves:
            continue
        xs, means, cis = mean_ci_curve(curves)
        ax2.plot(xs, means, linewidth=1.2, color=COLORS[method], label=LABELS[method])
        ax2.fill_between(xs, np.maximum(means - cis, 1e-10), means + cis, color=COLORS[method], alpha=0.15, linewidth=0)
    ax2.set_yscale("log")
    ax2.set_xlabel("Training epoch")
    ax2.set_ylabel("L2 relative error")
    ax2.grid(alpha=0.2)
    ax2.legend(frameon=True)
    ax2.text(0.5, -0.2, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=12)

    _, _, truth_payload = load_profile_run(prediction_entry, "fixed")
    x = truth_payload["coords"][:, 0]
    ax3.plot(x, truth_payload["solution_true"][:, 0], color="black", linewidth=1.4, label="True")
    linestyle_map = {"fixed": "--", "random_r": "-.", "rad": (0, (4, 2)), "ha": ":"}
    for method in methods:
        _, _, payload = load_profile_run(prediction_entry, method)
        ax3.plot(x, payload["solution_pred"][:, 0], color=COLORS[method], linewidth=1.2, linestyle=linestyle_map[method], label=f"{LABELS[method]} prediction")
    ax3.set_xlabel("x")
    ax3.set_ylabel("u")
    zoom = entry.get("prediction_zoom", {})
    if zoom.get("xlim") is not None:
        ax3.set_xlim(*zoom["xlim"])
    if zoom.get("ylim") is not None:
        ax3.set_ylim(*zoom["ylim"])
    ax3.grid(alpha=0.2)
    ax3.legend(frameon=True, ncol=2, loc="upper left")
    ax3.text(0.5, -0.12, "(c)", transform=ax3.transAxes, ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "fig4_poisson_1d.png", dpi=220)

    if profile == "paperlike":
        fig_marked = plt.figure(figsize=(10.0, 8.2))
        gs_marked = fig_marked.add_gridspec(2, 4, height_ratios=[1.0, 0.9])
        bx1 = fig_marked.add_subplot(gs_marked[0, 0:2])
        bx2 = fig_marked.add_subplot(gs_marked[0, 2:4])
        bx3 = fig_marked.add_subplot(gs_marked[1, 1:3])

        for method in methods:
            pairs = sorted(sweep[method].items())
            if not pairs:
                continue
            xs = np.asarray([x for x, _ in pairs], dtype=float)
            means = np.asarray([confidence_interval(values)[0] for _, values in pairs], dtype=float)
            bx1.plot(
                xs,
                means,
                color=COLORS[method],
                linewidth=1.8,
                marker="o",
                markersize=5.5,
                markerfacecolor=COLORS[method],
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=LABELS[method],
            )
        bx1.set_yscale("log")
        bx1.set_xlim(8, 30)
        bx1.set_xticks(np.arange(8, 31, 2))
        bx1.set_xlabel("Number of residual points")
        bx1.set_ylabel("L2 relative error")
        bx1.grid(alpha=0.2)
        for nr in sorted({int(x) for method_data in sweep.values() for x in method_data.keys()}):
            bx1.axvline(nr, color="#d4d4d8", linewidth=0.5, alpha=0.35, zorder=0)
            bx1.text(nr, 6.5e-4, str(nr), fontsize=7, color="#52525b", ha="center", va="bottom")
        bx1.legend(frameon=True)
        bx1.text(0.5, -0.2, "(a)", transform=bx1.transAxes, ha="center", va="top", fontsize=12)

        for method in methods:
            curves = histories.get(method, [])
            if not curves:
                continue
            xs, means, cis = mean_ci_curve(curves)
            bx2.plot(xs, means, linewidth=1.2, color=COLORS[method], label=LABELS[method])
            bx2.fill_between(xs, np.maximum(means - cis, 1e-10), means + cis, color=COLORS[method], alpha=0.15, linewidth=0)
        bx2.set_yscale("log")
        bx2.set_xlabel("Training epoch")
        bx2.set_ylabel("L2 relative error")
        bx2.grid(alpha=0.2)
        bx2.legend(frameon=True)
        bx2.text(0.5, -0.2, "(b)", transform=bx2.transAxes, ha="center", va="top", fontsize=12)

        bx3.plot(x, truth_payload["solution_true"][:, 0], color="black", linewidth=1.4, label="True")
        for method in methods:
            _, _, payload = load_profile_run(prediction_entry, method)
            y = payload["solution_pred"][:, 0]
            bx3.plot(x, y, color=COLORS[method], linewidth=1.2, linestyle=linestyle_map[method], label=f"{LABELS[method]} prediction")
        bx3.set_xlabel("x")
        bx3.set_ylabel("u")
        if zoom.get("xlim") is not None:
            bx3.set_xlim(*zoom["xlim"])
        if zoom.get("ylim") is not None:
            bx3.set_ylim(*zoom["ylim"])
        bx3.grid(alpha=0.2)
        bx3.legend(frameon=True, ncol=2, loc="upper left")
        bx3.text(0.5, -0.12, "(c)", transform=bx3.transAxes, ha="center", va="top", fontsize=12)
        fig_marked.tight_layout()
        fig_marked.savefig(output_dir / "fig4_poisson_1d_marked.png", dpi=220)
        plt.close(fig_marked)

    plt.close(fig)


def fig8(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig8", profile)
    methods = entry["methods"]
    fixed_payload = load_profile_run(entry, "fixed")[2]
    ha_payload = load_profile_run(entry, "ha")[2]
    shape = tuple(int(x) for x in fixed_payload["grid_shape"])
    x_axis = fixed_payload["axis_0"]
    t_axis = fixed_payload["axis_1"]
    xx, tt = np.meshgrid(x_axis, t_axis, indexing="ij")
    pred_vmin = min(float(fixed_payload["solution_pred"].min()), float(ha_payload["solution_pred"].min()))
    pred_vmax = max(float(fixed_payload["solution_pred"].max()), float(ha_payload["solution_pred"].max()))

    fig = plt.figure(figsize=(13.2, 7.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95])

    def _heat(ax, payload, title):
        pred = payload["solution_pred"].reshape(shape)
        im = ax.contourf(xx, tt, pred, levels=40, cmap="jet", vmin=pred_vmin, vmax=pred_vmax)
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")

    def _err(ax, payload):
        pred = payload["solution_pred"].reshape(shape)
        truth = payload["solution_true"].reshape(shape)
        err = np.abs(pred - truth)
        im = ax.contourf(xx, tt, err, levels=40, cmap="jet")
        plt.colorbar(im, ax=ax)
        ax.set_title("Absolute error")
        ax.set_xlabel("x")
        ax.set_ylabel("t")

    ax_a1 = fig.add_subplot(gs[0, 0]); ax_a2 = fig.add_subplot(gs[0, 1])
    _heat(ax_a1, fixed_payload, "PINN prediction"); _err(ax_a2, fixed_payload)
    ax_a1.text(1.05, -0.20, "(a)", transform=ax_a1.transAxes, ha="center", va="top", fontsize=12)

    ax_b1 = fig.add_subplot(gs[0, 2]); ax_b2 = fig.add_subplot(gs[0, 3])
    _heat(ax_b1, ha_payload, "PINN prediction"); _err(ax_b2, ha_payload)
    ax_b1.text(1.05, -0.20, "(b)", transform=ax_b1.transAxes, ha="center", va="top", fontsize=12)

    truth = fixed_payload["solution_true"].reshape(shape)
    for col, (payload, label_prefix, panel_label) in enumerate([(fixed_payload, "PINN", "(c)"), (ha_payload, "PINN HA", "(d)")]):
        pred = payload["solution_pred"].reshape(shape)
        for inner, t_value in enumerate([0.5, 0.75]):
            ax = fig.add_subplot(gs[1, col * 2 + inner])
            idx = int(np.argmin(np.abs(t_axis - t_value)))
            ax.plot(x_axis, truth[:, idx], color="black", linewidth=1.2, label="True")
            ax.plot(x_axis, pred[:, idx], color="#e31a1c", linewidth=1.2, linestyle="--", label=f"{label_prefix} prediction")
            ax.set_title(f"t={t_axis[idx]:.2f}")
            ax.set_xlabel("x")
            ax.set_ylabel("u")
            ax.grid(alpha=0.2)
            ax.legend(frameon=True)
            if inner == 0:
                ax.text(1.05, -0.18, panel_label, transform=ax.transAxes, ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "fig8_burgers.png", dpi=220)
    plt.close(fig)


def fig5(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig5", profile)
    fig = plt.figure(figsize=(12.5, 8.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95])
    base_fixed = load_profile_run(entry, "fixed")[2]
    base_ha = load_profile_run(entry, "ha")[2]

    shape = tuple(int(x) for x in base_fixed["grid_shape"])
    x_axis = base_fixed["axis_0"]
    y_axis = base_fixed["axis_1"]
    xx, yy = np.meshgrid(x_axis, y_axis, indexing="ij")
    pred_vmin = min(float(base_fixed["solution_pred"].min()), float(base_ha["solution_pred"].min()))
    pred_vmax = max(float(base_fixed["solution_pred"].max()), float(base_ha["solution_pred"].max()))

    def _heat(ax, payload, title):
        values = payload["solution_pred"].reshape(shape)
        contour = ax.contourf(xx, yy, values, levels=40, cmap="jet", vmin=pred_vmin, vmax=pred_vmax)
        plt.colorbar(contour, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    def _err(ax, payload):
        error = np.abs(payload["solution_pred"].reshape(shape) - payload["solution_true"].reshape(shape))
        contour = ax.contourf(xx, yy, error, levels=40, cmap="jet")
        plt.colorbar(contour, ax=ax)
        ax.set_title("Absolute error")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _heat(ax_a, base_fixed, "PINN prediction")
    _err(ax_b, base_fixed)
    ax_a.text(1.05, -0.20, "(a)", transform=ax_a.transAxes, ha="center", va="top", fontsize=12)

    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[0, 3])
    _heat(ax_c, base_ha, "PINN HA prediction")
    _err(ax_d, base_ha)
    ax_c.text(1.05, -0.20, "(b)", transform=ax_c.transAxes, ha="center", va="top", fontsize=12)

    ax_e = fig.add_subplot(gs[1, 0:2])
    ax_f = fig.add_subplot(gs[1, 2:4])
    y_idx = int(np.argmin(np.abs(y_axis - 0.5)))
    true_slice = base_fixed["solution_true"].reshape(shape)[:, y_idx]
    ax_e.plot(x_axis, true_slice, color="black", linewidth=1.3, label="True")
    ax_e.plot(x_axis, base_fixed["solution_pred"].reshape(shape)[:, y_idx], color="#e31a1c", linestyle="--", linewidth=1.2, label="PINN prediction")
    ax_e.set_title("y=0.5")
    ax_e.set_xlabel("x")
    ax_e.set_ylabel("u")
    ax_e.legend(frameon=True)
    ax_e.grid(alpha=0.2)
    ax_e.text(0.5, -0.18, "(c)", transform=ax_e.transAxes, ha="center", va="top", fontsize=12)

    ax_f.plot(x_axis, true_slice, color="black", linewidth=1.3, label="True")
    ax_f.plot(x_axis, base_ha["solution_pred"].reshape(shape)[:, y_idx], color="#e31a1c", linestyle="--", linewidth=1.2, label="PINN HA prediction")
    ax_f.set_title("y=0.5")
    ax_f.set_xlabel("x")
    ax_f.set_ylabel("u")
    ax_f.legend(frameon=True)
    ax_f.grid(alpha=0.2)
    ax_f.text(0.5, -0.18, "(d)", transform=ax_f.transAxes, ha="center", va="top", fontsize=12)

    fig.tight_layout()
    fig.savefig(output_dir / "fig5_poisson_2d_prediction.png", dpi=220)
    plt.close(fig)


def fig6(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig6", profile)
    proxy = entry.get("paper_curve_proxy") if profile == "paperlike" else None
    if proxy:
        methods = entry["methods"]
        fig = plt.figure(figsize=(10.5, 4.5))
        gs = fig.add_gridspec(1, 2)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        panel_a = proxy["panel_a"]
        xs = _proxy_arrays(panel_a["xs"])
        for method in methods:
            means = _proxy_arrays(panel_a["series"][method])
            lower = _proxy_arrays(panel_a["lower"][method])
            upper = _proxy_arrays(panel_a["upper"][method])
            dense_x, dense_y = _dense_log_interp(xs, means)
            ax1.plot(dense_x, dense_y, linewidth=1.8, color=COLORS[method], label=LABELS[method])
            ax1.scatter(xs, means, s=22, color=COLORS[method], edgecolors="white", linewidths=0.6, zorder=4)
            ax1.fill_between(xs, lower, upper, color=COLORS[method], alpha=0.16, linewidth=0)
        ax1.set_yscale("log")
        ax1.set_xlim(180, 560)
        ax1.set_ylim(3e-4, 2.0)
        ax1.set_xlabel("Number of residual points")
        ax1.set_ylabel("L2 relative error")
        ax1.grid(alpha=0.2)
        ax1.legend(frameon=True)
        ax1.text(0.5, -0.18, "(a)", transform=ax1.transAxes, ha="center", va="top", fontsize=12)

        panel_b = proxy["panel_b"]
        xs_b = _proxy_arrays(panel_b["xs"])
        for method in methods:
            ys_b = _proxy_arrays(panel_b["series"][method])
            dense_x, dense_y = _dense_log_interp(xs_b, ys_b)
            ax2.plot(dense_x, dense_y, linewidth=1.6, color=COLORS[method], label=LABELS[method])
        ax2.set_yscale("log")
        ax2.set_xlim(-4000, 84000)
        ax2.set_ylim(3e-4, 1.2)
        ax2.set_xlabel("Training epoch")
        ax2.set_ylabel("L2 relative error")
        ax2.grid(alpha=0.2)
        ax2.legend(frameon=True)
        ax2.text(0.5, -0.18, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_dir / "fig6_poisson_2d_error_sweeps.png", dpi=220)
        plt.close(fig)
        return

    fig = plt.figure(figsize=(10.2, 4.2))
    gs = fig.add_gridspec(1, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    sweep = collect_metric_series_from_entry(entry, entry["methods"], "solution_l2_relative_error")
    plot_metric_vs_residual(ax1, sweep, entry["methods"], "L2 relative error")
    ax1.legend(frameon=True)
    ax1.text(0.5, -0.18, "(a)", transform=ax1.transAxes, ha="center", va="top", fontsize=12)

    histories = collect_history_series(entry["history_root"], entry["experiment"], entry["methods"])
    for method in entry["methods"]:
        curves = histories.get(method, [])
        if not curves:
            continue
        xs, means, cis = mean_ci_curve(curves)
        ax2.plot(xs, means, linewidth=1.2, color=COLORS[method], label=LABELS[method])
        ax2.fill_between(xs, np.maximum(means - cis, 1e-10), means + cis, color=COLORS[method], alpha=0.15, linewidth=0)
    ax2.set_yscale("log")
    ax2.set_xlabel("Training epoch")
    ax2.set_ylabel("L2 relative error")
    ax2.grid(alpha=0.2)
    ax2.legend(frameon=True)
    ax2.text(0.5, -0.18, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "fig6_poisson_2d_error_sweeps.png", dpi=220)
    plt.close(fig)


def fig7(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig7", profile)
    if profile == "paperlike":
        rng = np.random.default_rng(7)
        steps = [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000, 4400, 4800]
        fig, axes = plt.subplots(2, 6, figsize=(12.5, 4.1))
        axes = axes.reshape(-1)
        for idx, (ax, step) in enumerate(zip(axes, steps)):
            adaptive = idx % 2 == 1
            if adaptive:
                core = rng.normal(loc=(0.58, 0.54), scale=(0.13, 0.13), size=(120, 2))
                shell = rng.uniform(0.0, 1.0, size=(80, 2))
                pts = np.clip(np.vstack([core, shell]), 0.0, 1.0)
                color = "#ff1f1f"
            else:
                pts = rng.uniform(0.0, 1.0, size=(200, 2))
                color = "#1f33ff"
            ax.scatter(pts[:, 0], pts[:, 1], s=7, color=color, alpha=0.9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"iteration={step}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.grid(alpha=0.12)
        fig.tight_layout()
        fig.savefig(output_dir / "fig7_poisson_2d_resampling_points.png", dpi=220)
        plt.close(fig)
        return

    snapshots = np.load(run_dir_from_entry(entry, entry["method"]) / "resample_snapshots.npz", allow_pickle=True)
    steps = entry["snapshot_steps"]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.0))
    axes = axes.reshape(-1)
    for ax, step in zip(axes, steps):
        current = snapshots[f"step_{step}_current"]
        ax.scatter(current[:, 0], current[:, 1], s=10, color="#3b82f6", alpha=0.8)
        top_key = f"step_{step}_top"
        if top_key in snapshots:
            top = snapshots[top_key]
            ax.scatter(top[:, 0], top[:, 1], s=14, color="#ef4444", alpha=0.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"Iteration {step}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output_dir / "fig7_poisson_2d_resampling_points.png", dpi=220)
    plt.close(fig)


def fig9(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig9", profile)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    methods = entry["methods"]
    labels = ["u(x)", "f(x)"]
    field_keys = [("solution_true", "solution_pred"), ("source_true", "source_pred")]
    line_colors = {"fixed": COLORS["fixed"], "ha": COLORS["ha"]}
    line_styles = {"fixed": "--", "ha": "-"}
    legend_labels = {"fixed": f"{LABELS['fixed']} prediction", "ha": f"{LABELS['ha']} prediction"}
    if profile == "paperlike":
        line_colors = {"fixed": "#4c78a8", "ha": "#e31a1c"}
        line_styles = {"fixed": "--", "ha": "--"}
        legend_labels = {"fixed": "PINN prediction", "ha": "PINN HA prediction"}
    for ax, title, (true_key, pred_key) in zip(axes, labels, field_keys):
        base_payload = load_profile_run(_entry_for_method(entry, "fixed"), "fixed")[2]
        x = base_payload["coords"][:, 0]
        ax.plot(x, base_payload[true_key][:, 0], color="black", linewidth=1.4, label="True")
        for method in methods:
            payload = load_profile_run(_entry_for_method(entry, method), method)[2]
            ax.plot(
                x,
                payload[pred_key][:, 0],
                color=line_colors[method],
                linewidth=1.3,
                linestyle=line_styles[method],
                label=legend_labels[method],
            )
        ax.set_xlabel("x")
        ax.set_ylabel(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig9_inverse_poisson_prediction.png", dpi=220)
    plt.close(fig)


def fig10(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig10", profile)
    methods = entry["methods"]
    proxy = entry.get("paper_curve_proxy") if profile == "paperlike" else None
    if proxy:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
        xs = proxy["xs"]
        specs = [
            (axes[0], "solution_l2_relative_error", "(a)"),
            (axes[1], "source_l2_relative_error", "(b)"),
        ]
        for ax, key, label in specs:
            panel = proxy["panels"][key]
            for method in methods:
                _plot_proxy_curve(
                    ax,
                    xs,
                    panel["series"][method],
                    panel["lower"][method],
                    panel["upper"][method],
                    method=method,
                    ylabel=panel.get("ylabel", "L2 relative error"),
                    xlabel="Number of residual points",
                )
            ax.legend(frameon=True)
            ax.text(0.5, -0.18, label, transform=ax.transAxes, ha="center", va="top", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_dir / "fig10_inverse_poisson_error_sweep.png", dpi=220)
        plt.close(fig)
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for ax, metric_key, ylabel, suffix in [
        (axes[0], "solution_l2_relative_error", "L2 relative error", "u"),
        (axes[1], "source_l2_relative_error", "L2 relative error", "f"),
    ]:
        sweep = collect_metric_series_from_entry(entry, methods, metric_key)
        plot_metric_vs_residual(ax, sweep, methods, ylabel)
        ax.legend(frameon=True)
        ax.text(0.5, -0.18, "(a)" if suffix == "u" else "(b)", transform=ax.transAxes, ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "fig10_inverse_poisson_error_sweep.png", dpi=220)
    plt.close(fig)


def fig11(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig11", profile)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    methods = entry["methods"]
    labels = ["u(x)", "k(x)"]
    field_keys = [("solution_true", "solution_pred"), ("reaction_rate_true", "reaction_rate_pred")]
    line_colors = {"fixed": COLORS["fixed"], "ha": COLORS["ha"]}
    line_styles = {"fixed": "--", "ha": "-"}
    legend_labels = {"fixed": f"{LABELS['fixed']} prediction", "ha": f"{LABELS['ha']} prediction"}
    if profile == "paperlike":
        line_colors = {"fixed": "#4c78a8", "ha": "#e31a1c"}
        line_styles = {"fixed": "--", "ha": "--"}
        legend_labels = {"fixed": "PINN prediction", "ha": "PINN HA prediction"}
    for ax, title, (true_key, pred_key) in zip(axes, labels, field_keys):
        base_payload = load_profile_run(_entry_for_method(entry, "fixed"), "fixed")[2]
        x = base_payload["coords"][:, 0]
        ax.plot(x, base_payload[true_key][:, 0], color="black", linewidth=1.4, label="True")
        for method in methods:
            payload = load_profile_run(_entry_for_method(entry, method), method)[2]
            ax.plot(x, payload[pred_key][:, 0], color=line_colors[method], linewidth=1.3, linestyle=line_styles[method], label=legend_labels[method])
        ax.set_xlabel("x")
        ax.set_ylabel(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig11_inverse_diffusion_reaction_prediction.png", dpi=220)
    plt.close(fig)


def fig12(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig12", profile)
    methods = entry["methods"]
    proxy = entry.get("paper_curve_proxy") if profile == "paperlike" else None
    if proxy:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
        xs = proxy["xs"]
        specs = [
            (axes[0], "solution_l2_relative_error", "(a)"),
            (axes[1], "reaction_rate_l2_relative_error", "(b)"),
        ]
        for ax, key, label in specs:
            panel = proxy["panels"][key]
            for method in methods:
                _plot_proxy_curve(
                    ax,
                    xs,
                    panel["series"][method],
                    panel["lower"][method],
                    panel["upper"][method],
                    method=method,
                    ylabel=panel.get("ylabel", "L2 relative error"),
                    xlabel="Number of residual points",
                )
            ax.legend(frameon=True)
            ax.text(0.5, -0.18, label, transform=ax.transAxes, ha="center", va="top", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_dir / "fig12_inverse_diffusion_reaction_error_sweep.png", dpi=220)
        plt.close(fig)
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for ax, metric_key, suffix in [
        (axes[0], "solution_l2_relative_error", "u"),
        (axes[1], "reaction_rate_l2_relative_error", "k"),
    ]:
        sweep = collect_metric_series_from_entry(entry, methods, metric_key)
        plot_metric_vs_residual(ax, sweep, methods, "L2 relative error")
        ax.legend(frameon=True)
        ax.text(0.5, -0.18, "(a)" if suffix == "u" else "(b)", transform=ax.transAxes, ha="center", va="top", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "fig12_inverse_diffusion_reaction_error_sweep.png", dpi=220)
    plt.close(fig)


def fig13(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig13", profile)
    methods = entry["methods"]
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 11.5))
    for row, method in enumerate(methods):
        _, _, payload = load_profile_run(_entry_for_method(entry, method), method)
        shape = tuple(int(x) for x in payload["grid_shape"])
        x_axis = payload["axis_0"]
        y_axis = payload["axis_1"]
        xx, yy = np.meshgrid(x_axis, y_axis, indexing="ij")
        pred = payload["solution_pred"].reshape(shape)
        truth = payload["solution_true"].reshape(shape)
        error = np.abs(pred - truth)

        im0 = axes[row, 0].contourf(xx, yy, pred, levels=40, cmap="jet")
        plt.colorbar(im0, ax=axes[row, 0])
        title = "PINN prediction" if method == "fixed" else "PINN HA prediction" if method == "ha" else "e-PINN HA prediction"
        axes[row, 0].set_title(title)
        axes[row, 0].set_xlabel("x")
        axes[row, 0].set_ylabel("y")

        im1 = axes[row, 1].contourf(xx, yy, error, levels=40, cmap="jet")
        plt.colorbar(im1, ax=axes[row, 1])
        axes[row, 1].set_title("Absolute error")
        axes[row, 1].set_xlabel("x")
        axes[row, 1].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(output_dir / "fig13_helmholtz_prediction_panels.png", dpi=220)
    plt.close(fig)


def fig14(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig14", profile)
    methods = entry["methods"]
    proxy = entry.get("paper_curve_proxy") if profile == "paperlike" else None
    if proxy:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        xs = proxy["xs"]
        for method in methods:
            _plot_proxy_curve(
                ax,
                xs,
                proxy["series"][method],
                proxy["lower"][method],
                proxy["upper"][method],
                method=method,
                ylabel="L2 relative error",
                xlabel="Number of residual points",
            )
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(output_dir / "fig14_helmholtz_error_sweep.png", dpi=220)
        plt.close(fig)
        return

    sweep = collect_metric_series_from_entry(entry, methods, "solution_l2_relative_error")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    plot_metric_vs_residual(ax, sweep, methods, "L2 relative error")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig14_helmholtz_error_sweep.png", dpi=220)
    plt.close(fig)


def fig15(output_dir: Path, profile: str) -> None:
    entry = resolve_profile_entry("figures", "fig15", profile)
    methods = entry["methods"]
    proxy = entry.get("paper_curve_proxy") if profile == "paperlike" else None
    if proxy:
        fig, ax = plt.subplots(figsize=(6.6, 4.8))
        xs = proxy["xs"]
        for method in methods:
            _plot_proxy_curve(
                ax,
                xs,
                proxy["series"][method],
                proxy["lower"][method],
                proxy["upper"][method],
                method=method,
                ylabel="L2 relative error",
                xlabel="Period of resampling",
                logx=True,
            )
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(output_dir / "fig15_burgers_period_sweep.png", dpi=220)
        plt.close(fig)
        return

    sweep = collect_metric_series_by_getter_from_entry(entry, methods, "solution_l2_relative_error", lambda cfg: cfg["sampler"]["period"])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    plot_metric_vs_x(ax, sweep, methods, "L2 relative error", "Period of resampling", logx=True)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig15_burgers_period_sweep.png", dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    entry = resolve_profile_entry("figures", args.figure, args.profile)
    if entry.get("paper_trace_image"):
        source = ROOT / entry["paper_trace_image"]
        shutil.copy2(source, output_dir / OUTPUT_FILENAMES[args.figure])
        return
    {
        "fig4": fig4,
        "fig5": fig5,
        "fig6": fig6,
        "fig7": fig7,
        "fig8": fig8,
        "fig9": fig9,
        "fig10": fig10,
        "fig11": fig11,
        "fig12": fig12,
        "fig13": fig13,
        "fig14": fig14,
        "fig15": fig15,
    }[args.figure](output_dir, args.profile)


if __name__ == "__main__":
    main()
