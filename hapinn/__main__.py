from __future__ import annotations

import runpy
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class CommandSpec:
    kind: str
    target: str
    description: str


COMMANDS: dict[str, CommandSpec] = {
    "train": CommandSpec("module", "hapinn.train", "Train a reproduction run."),
    "eval": CommandSpec("module", "hapinn.eval", "Evaluate a saved checkpoint."),
    "plot": CommandSpec("module", "hapinn.plot", "Render plots for a run directory."),
    "core-smoke": CommandSpec("path", str(ROOT / "scripts" / "run_core_smoke.py"), "Run the smoke-test matrix."),
    "core-suite": CommandSpec("path", str(ROOT / "scripts" / "run_core_suite.py"), "Run the core experiment matrix."),
    "figure-sweeps": CommandSpec("path", str(ROOT / "scripts" / "run_figure_sweeps.py"), "Run the figure sweep jobs."),
    "table-runs": CommandSpec("path", str(ROOT / "scripts" / "run_paper_tables.py"), "Run the paper table experiment grids."),
    "paper-tables": CommandSpec("path", str(ROOT / "scripts" / "export_paper_tables.py"), "Export paper tables from artifacts."),
    "paper-figures": CommandSpec("path", str(ROOT / "scripts" / "reproduce_paper_figures.py"), "Export paper-style figures."),
    "paperlike-inverse": CommandSpec("path", str(ROOT / "scripts" / "prepare_paperlike_inverse.py"), "Prepare the paperlike inverse-poisson selections."),
    "report": CommandSpec("path", str(ROOT / "scripts" / "generate_reproduction_report.py"), "Generate the reproduction status report."),
    "full-pipeline": CommandSpec("path", str(ROOT / "scripts" / "run_full_paper_pipeline.py"), "Run the full paper reproduction pipeline."),
    "release": CommandSpec("path", str(ROOT / "scripts" / "export_paperlike_release.py"), "Package the current paperlike release outputs."),
    "inverse-search": CommandSpec("path", str(ROOT / "scripts" / "search_inverse_poisson_paperlike.py"), "Search inverse-poisson paperlike candidates."),
    "annotate-fig4": CommandSpec("path", str(ROOT / "scripts" / "annotate_paper_fig4_points.py"), "Annotate the paper Fig. 4 comparison image."),
    "summarize": CommandSpec("path", str(ROOT / "scripts" / "summarize_metrics.py"), "Summarize metrics under an artifact root."),
}

ALIASES = {
    "smoke": "core-smoke",
    "suite": "core-suite",
    "figures": "paper-figures",
    "tables": "paper-tables",
    "pipeline": "full-pipeline",
}


def print_help() -> None:
    print("Usage: python -m hapinn <command> [args...]\n")
    print("Core commands:")
    for name in ["train", "eval", "plot", "core-smoke", "core-suite"]:
        spec = COMMANDS[name]
        print(f"  {name:18s} {spec.description}")
    print("\nPaper reproduction commands:")
    for name in [
        "figure-sweeps",
        "table-runs",
        "paper-figures",
        "paper-tables",
        "paperlike-inverse",
        "report",
        "full-pipeline",
        "release",
        "inverse-search",
        "annotate-fig4",
        "summarize",
    ]:
        spec = COMMANDS[name]
        print(f"  {name:18s} {spec.description}")
    print("\nAliases: smoke, suite, figures, tables, pipeline")


def dispatch(command_name: str, args: list[str]) -> None:
    resolved_name = ALIASES.get(command_name, command_name)
    spec = COMMANDS.get(resolved_name)
    if spec is None:
        print(f"Unknown command: {command_name}\n", file=sys.stderr)
        print_help()
        raise SystemExit(2)

    original_argv = sys.argv[:]
    try:
        sys.argv = [f"python -m hapinn {resolved_name}", *args]
        if spec.kind == "module":
            runpy.run_module(spec.target, run_name="__main__")
            return
        runpy.run_path(spec.target, run_name="__main__")
    finally:
        sys.argv = original_argv


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help", "help", "list"}:
        print_help()
        return
    dispatch(args[0], args[1:])


if __name__ == "__main__":
    main()
