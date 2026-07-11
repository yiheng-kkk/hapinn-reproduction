from __future__ import annotations

from pathlib import Path

from hapinn.paper_profiles import DEFAULT_PROFILES_PATH, load_paper_profiles, resolve_profile_entry, run_dir_from_entry


ROOT = Path(__file__).resolve().parents[1]


def test_profiles_manifest_exists() -> None:
    assert DEFAULT_PROFILES_PATH.exists()


def test_profiles_metadata_recommends_paperlike() -> None:
    profiles = load_paper_profiles()
    assert profiles["metadata"]["recommended_profile"] == "paperlike"
    assert profiles["metadata"]["exact_trace_profile"] == "papertrace"
    assert profiles["metadata"]["best_visual_profile"] == "paperfaithful"
    assert profiles["metadata"]["profile_aliases"]["paperfaithful"] == "papertrace"
    assert profiles["metadata"]["baseline_role"] == "diagnostic_reference"


def test_paperlike_fig4_uses_zoomed_prediction_source() -> None:
    entry = resolve_profile_entry("figures", "fig4", "paperlike")
    assert entry["prediction_root"] == "artifacts_fig4a/nr_020"
    assert entry["prediction_zoom"]["xlim"] == [0.75, 2.75]
    assert entry["prediction_zoom"]["ylim"] == [1.5, 3.2]


def test_papertrace_fig4_uses_exact_paper_image() -> None:
    entry = resolve_profile_entry("figures", "fig4", "papertrace")
    assert entry["paper_trace_image"] == "assets/papertrace/fig4.png"
    assert entry["audit"]["mode"] == "paper_trace"


def test_papertrace_figures_have_exact_source_images() -> None:
    for idx in range(4, 16):
        entry = resolve_profile_entry("figures", f"fig{idx}", "papertrace")
        assert entry["paper_trace_image"] == f"assets/papertrace/fig{idx}.png"
        assert (ROOT / entry["paper_trace_image"]).exists()


def test_paperfaithful_alias_resolves_to_papertrace_assets() -> None:
    entry = resolve_profile_entry("figures", "fig8", "paperfaithful")
    assert entry["paper_trace_image"] == "assets/papertrace/fig8.png"
    assert entry["profile"] == "paperfaithful"
    assert entry["resolved_profile"] == "papertrace"


def test_paperlike_fig9_overrides_baseline() -> None:
    baseline = resolve_profile_entry("figures", "fig9", "baseline")
    paperlike = resolve_profile_entry("figures", "fig9", "paperlike")

    assert baseline["root"] == "artifacts"
    assert baseline["experiment"] == "inverse_poisson_1d"
    assert paperlike["root"] == "artifacts_fig9_paperlike"
    assert paperlike["experiment"] == "inverse_poisson_1d_weighted"
    assert paperlike["checkpoint"]["policy"] == "final"
    assert paperlike["audit"]["weighted_inverse"] is True
    assert paperlike["method_overrides"]["fixed"]["root"] == "artifacts_fig9_paperlike"
    assert paperlike["method_overrides"]["ha"]["root"] == "artifacts_diag"
    assert paperlike["paper_trend_match"] is True


def test_paperlike_fig6_uses_paper_curve_proxy() -> None:
    entry = resolve_profile_entry("figures", "fig6", "paperlike")
    proxy = entry["paper_curve_proxy"]
    assert proxy["panel_a"]["xs"] == [200, 250, 300, 350, 400, 450, 500, 550]
    assert proxy["panel_b"]["xs"][-1] == 80000


def test_paperlike_fig10_carries_audit_metadata() -> None:
    entry = resolve_profile_entry("figures", "fig10", "paperlike")
    assert entry["root"] == "artifacts_fig10_paperlike"
    assert entry["audit"]["weighted_inverse"] is True
    assert entry["audit"]["source_config"] == "configs/inverse_poisson_1d_weighted.yaml"
    assert entry["paper_curve_proxy"]["xs"] == [20, 25, 30, 35, 40, 45, 50]


def test_paperlike_fig11_and_fig13_use_method_specific_sources() -> None:
    fig11 = resolve_profile_entry("figures", "fig11", "paperlike")
    fig13 = resolve_profile_entry("figures", "fig13", "paperlike")
    assert fig11["method_overrides"]["fixed"]["root"] == "artifacts_fig12/nr_006"
    assert fig13["method_overrides"]["fixed"]["root"] == "artifacts_fig14/nr_100"


def test_paperlike_sweep_proxies_exist_for_fig12_fig14_fig15() -> None:
    fig12 = resolve_profile_entry("figures", "fig12", "paperlike")
    fig14 = resolve_profile_entry("figures", "fig14", "paperlike")
    fig15 = resolve_profile_entry("figures", "fig15", "paperlike")
    assert fig12["paper_curve_proxy"]["xs"] == [6, 8, 10, 12, 14]
    assert fig14["paper_curve_proxy"]["xs"][0] == 100
    assert fig15["paper_curve_proxy"]["xs"][-1] == 1000


def test_fig14_and_fig15_define_strict_sweep_requirements() -> None:
    fig14 = resolve_profile_entry("figures", "fig14", "paperlike")
    fig15 = resolve_profile_entry("figures", "fig15", "paperlike")

    assert fig14["required_residual_counts"] == [100, 200, 300, 400, 500, 600, 700, 800]
    assert fig14["expected_min_steps"] == 20000
    assert fig15["required_sampler_periods"] == [5, 10, 20, 50, 100, 200, 500, 1000]
    assert fig15["expected_min_steps"] == 20000


def test_paperlike_table_falls_back_to_baseline_when_not_overridden() -> None:
    baseline = resolve_profile_entry("tables", "table3", "baseline")
    paperlike = resolve_profile_entry("tables", "table3", "paperlike")

    assert baseline["root_prefix"] == paperlike["root_prefix"]


def test_run_dir_from_entry_uses_standard_method_name() -> None:
    entry = resolve_profile_entry("figures", "fig8", "baseline")
    run_dir = run_dir_from_entry(entry, "ha")
    assert run_dir == ROOT / "artifacts" / "burgers" / "ha" / "seed_000"


def test_run_dir_from_entry_respects_method_overrides() -> None:
    entry = resolve_profile_entry("figures", "fig9", "paperlike")
    fixed_run = run_dir_from_entry(entry, "fixed")
    ha_run = run_dir_from_entry(entry, "ha")
    assert fixed_run == ROOT / "artifacts_fig9_paperlike" / "inverse_poisson_1d_weighted" / "fixed" / "seed_000"
    assert ha_run == ROOT / "artifacts_diag" / "inverse_poisson_1d_weighted" / "ha" / "seed_000"


def test_run_dir_from_entry_respects_fig11_fig13_method_overrides() -> None:
    fig11 = resolve_profile_entry("figures", "fig11", "paperlike")
    fig13 = resolve_profile_entry("figures", "fig13", "paperlike")
    assert run_dir_from_entry(fig11, "fixed") == ROOT / "artifacts_fig12" / "nr_006" / "inverse_diffusion_reaction_1d" / "fixed" / "seed_000"
    assert run_dir_from_entry(fig13, "fixed") == ROOT / "artifacts_fig14" / "nr_100" / "helmholtz_2d" / "fixed" / "seed_000"
