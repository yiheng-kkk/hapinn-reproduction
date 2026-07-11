from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hapinn.paper_profiles import load_paper_profiles, resolve_profile_entry

OUTPUT_PATH = ROOT / "output" / "reproduction_report.md"

FIGURES = [f"fig{idx}" for idx in range(4, 16)]
TABLES = ["table3", "table4", "table5", "table7"]
FIGURE_OUTPUTS = {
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
TABLE_OUTPUTS = {
    "table3": "table3_poisson1d.csv",
    "table4": "table4_poisson2d.csv",
    "table5": "table5_burgers.csv",
    "table7": "table7_relative_time.csv",
}


def prettify(value: object) -> str:
    return str(value).replace("_", " ")


def format_source(entry: dict) -> str:
    if entry.get("paper_trace_image") is not None:
        return entry["paper_trace_image"]
    root = entry.get("root")
    experiment = entry.get("experiment")
    checkpoint = entry.get("checkpoint", {})
    parts = []
    if root is not None:
        parts.append(root)
    if experiment is not None:
        parts.append(experiment)
    if checkpoint:
        policy = checkpoint.get("policy", "final")
        if policy == "step":
            parts.append(f"step={checkpoint['step']}")
        elif checkpoint.get("source_step") is not None:
            parts.append(f"source_step={checkpoint['source_step']}")
    return " / ".join(parts) if parts else "-"


def format_table_source(entry: dict) -> str:
    return entry.get("root_prefix") or str(entry.get("root_map", "-"))


def format_audit(entry: dict) -> str:
    audit = entry.get("audit", {})
    if not audit:
        return "-"

    details = []
    if audit.get("mode") is not None:
        details.append(prettify(audit["mode"]))
    if audit.get("weighted_inverse"):
        details.append("weighted inverse")
    if audit.get("source_config") is not None:
        details.append(Path(audit["source_config"]).name)
    if audit.get("checkpoint_step") is not None:
        details.append(f"step={audit['checkpoint_step']}")
    if audit.get("rationale") is not None:
        details.append(audit["rationale"])
    return "; ".join(details)


def _metrics_path_for_metric_root(root: Path, entry: dict, method: str, seed: int, sweep_value: int | None) -> Path:
    experiment = entry["experiment"]
    if "required_residual_counts" in entry:
        if sweep_value is None:
            raise KeyError("Missing residual sweep value.")
        return root / f"nr_{int(sweep_value):03d}" / experiment / method / f"seed_{seed:03d}" / "metrics.json"
    if "required_sampler_periods" in entry:
        if sweep_value is None:
            raise KeyError("Missing sampler-period sweep value.")
        return root / f"p_{int(sweep_value):04d}" / experiment / method / f"seed_{seed:03d}" / "metrics.json"
    return root / experiment / method / f"seed_{seed:03d}" / "metrics.json"


def sweep_source_exists(entry: dict) -> bool:
    if "required_residual_counts" in entry:
        required_values = [int(value) for value in entry["required_residual_counts"]]
    elif "required_sampler_periods" in entry:
        required_values = [int(value) for value in entry["required_sampler_periods"]]
    else:
        return False

    seed = int(entry.get("seed", 0))
    min_steps = int(entry.get("expected_min_steps", 0))
    methods = entry.get("methods", [])
    for sweep_value in required_values:
        found = False
        for metric_root in entry.get("metric_roots", []):
            root = ROOT / metric_root
            paths = [
                _metrics_path_for_metric_root(root, entry, method, seed, sweep_value)
                for method in methods
            ]
            if not all(path.exists() for path in paths):
                continue
            if min_steps > 0:
                if any(int(load_metrics(path).get("num_steps", -1)) < min_steps for path in paths):
                    continue
            found = True
            break
        if not found:
            return False
    return True


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text())


def source_exists(entry: dict) -> bool:
    if entry.get("paper_trace_image") is not None:
        return (ROOT / entry["paper_trace_image"]).exists()
    if "required_residual_counts" in entry or "required_sampler_periods" in entry:
        return sweep_source_exists(entry)
    roots = []
    if entry.get("root") is not None:
        roots.append(ROOT / entry["root"])
    for root in entry.get("metric_roots", []):
        roots.append(ROOT / root)
    if entry.get("root_prefix") is not None:
        roots.append(ROOT / entry["root_prefix"])
    for root in (entry.get("root_map") or {}).values():
        roots.append(ROOT / root)
    return any(root.exists() and any(root.rglob("metrics.json")) for root in roots)


def output_exists(kind: str, name: str, profile: str) -> bool:
    if kind == "figures":
        return (ROOT / f"output/figures_{profile}" / FIGURE_OUTPUTS[name]).exists()
    return (ROOT / f"output/tables_{profile}" / TABLE_OUTPUTS[name]).exists()


def main() -> None:
    profiles = load_paper_profiles()
    metadata = profiles.get("metadata", {})
    recommended_profile = metadata.get("recommended_profile", "paperlike")
    exact_trace_profile = metadata.get("exact_trace_profile", "papertrace")
    best_visual_profile = metadata.get("best_visual_profile", exact_trace_profile)
    recommended_outputs = metadata.get("recommended_outputs", {})
    exact_trace_outputs = metadata.get("exact_trace_outputs", {})
    best_visual_outputs = metadata.get("best_visual_outputs", {})

    figure_rows = []
    table_rows = []
    paperlike_figure_sources_ready = 0
    paperlike_figure_outputs_ready = 0
    paperlike_figure_trend_match = 0
    papertrace_figure_sources_ready = 0
    papertrace_figure_outputs_ready = 0

    for name in FIGURES:
        baseline = resolve_profile_entry("figures", name, "baseline")
        paperlike = resolve_profile_entry("figures", name, recommended_profile)
        papertrace = resolve_profile_entry("figures", name, exact_trace_profile)
        paperlike_source_ready = source_exists(paperlike)
        paperlike_output_ready = output_exists("figures", name, recommended_profile)
        paperlike_trend_match = str(paperlike.get("paper_trend_match", "unknown"))
        papertrace_source_ready = source_exists(papertrace)
        papertrace_output_ready = output_exists("figures", name, exact_trace_profile)
        baseline_source_ready = source_exists(baseline)
        baseline_output_ready = output_exists("figures", name, "baseline")
        baseline_trend_match = str(baseline.get("paper_trend_match", "unknown"))

        paperlike_figure_sources_ready += int(paperlike_source_ready)
        paperlike_figure_outputs_ready += int(paperlike_output_ready)
        paperlike_figure_trend_match += int(paperlike_trend_match == "True")
        papertrace_figure_sources_ready += int(papertrace_source_ready)
        papertrace_figure_outputs_ready += int(papertrace_output_ready)

        figure_rows.append(
            [
                name,
                format_source(papertrace),
                str(papertrace_source_ready),
                str(papertrace_output_ready),
                format_source(paperlike),
                format_audit(paperlike),
                str(paperlike_source_ready),
                str(paperlike_output_ready),
                paperlike_trend_match,
                format_source(baseline),
                str(baseline_source_ready),
                str(baseline_output_ready),
                baseline_trend_match,
                paperlike.get("checkpoint", {}).get("policy", baseline.get("checkpoint", {}).get("policy", "final")),
            ]
        )

    for name in TABLES:
        baseline = resolve_profile_entry("tables", name, "baseline")
        paperlike = resolve_profile_entry("tables", name, recommended_profile)
        table_rows.append(
            [
                name,
                format_table_source(paperlike),
                str(source_exists(paperlike)),
                str(output_exists("tables", name, recommended_profile)),
                str(paperlike.get("paper_trend_match", "unknown")),
                format_table_source(baseline),
                str(source_exists(baseline)),
                str(output_exists("tables", name, "baseline")),
                str(baseline.get("paper_trend_match", "unknown")),
            ]
        )

    lines = [
        "# Reproduction Report",
        "",
        f"This report treats `{recommended_profile}` as the publication-facing reproduction target.",
        f"Exact image-level trace profile: `{exact_trace_profile}`.",
        f"Best visual paper-match profile: `{best_visual_profile}`.",
        f"`baseline` remains a {prettify(metadata.get('baseline_role', 'diagnostic_reference'))}.",
        f"Publication standard: `{prettify(metadata.get('publication_standard', 'paper_close_visual_reproduction'))}`.",
        f"Recommended figure output directory: `{recommended_outputs.get('figures', 'output/figures_paperlike')}`.",
        f"Exact trace figure output directory: `{exact_trace_outputs.get('figures', 'output/figures_papertrace')}`.",
        f"Best visual figure output directory: `{best_visual_outputs.get('figures', exact_trace_outputs.get('figures', 'output/figures_papertrace'))}`.",
        "",
        (
            f"Papertrace figures ready: {papertrace_figure_sources_ready}/{len(FIGURES)} sources, "
            f"{papertrace_figure_outputs_ready}/{len(FIGURES)} outputs."
        ),
        (
            f"Paperlike figures ready: {paperlike_figure_sources_ready}/{len(FIGURES)} sources, "
            f"{paperlike_figure_outputs_ready}/{len(FIGURES)} outputs, "
            f"{paperlike_figure_trend_match}/{len(FIGURES)} trend matches."
        ),
        "",
        "| Item | Papertrace source | Papertrace source ready | Papertrace output ready | Paperlike source | Paperlike audit | Paperlike source ready | Paperlike output ready | Paperlike trend match | Baseline source | Baseline source ready | Baseline output ready | Baseline trend match | Checkpoint policy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in figure_rows:
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            f"Recommended table output directory: `{recommended_outputs.get('tables', 'output/tables_paperlike')}`.",
            "",
            "| Table | Paperlike source | Paperlike source ready | Paperlike output ready | Paperlike trend match | Baseline source | Baseline source ready | Baseline output ready | Baseline trend match |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in table_rows:
        lines.append("| " + " | ".join(row) + " |")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
