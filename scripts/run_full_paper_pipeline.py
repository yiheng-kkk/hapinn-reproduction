from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    python = sys.executable

    for fig in ["fig4a", "fig4b", "fig5", "fig6a", "fig6b", "fig7", "fig10", "fig11", "fig12", "fig14", "fig15"]:
        run([python, "-m", "hapinn", "figure-sweeps", fig, "--seeds", "0"])

    run([python, "-m", "hapinn", "paperlike-inverse"])

    for table in ["table3", "table4", "table5"]:
        run([python, "-m", "hapinn", "table-runs", table, "--seeds", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
    run([python, "-m", "hapinn", "table-runs", "table7", "--seeds", "0"])

    for profile in ["baseline", "paperlike", "papertrace", "paperfaithful"]:
        for fig in ["fig4", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10", "fig11", "fig12", "fig13", "fig14", "fig15"]:
            run([python, "-m", "hapinn", "paper-figures", fig, "--profile", profile, "--output-dir", f"output/figures_{profile}"])
        if profile not in {"papertrace", "paperfaithful"}:
            run([python, "-m", "hapinn", "paper-tables", "--profile", profile, "--output-dir", f"output/tables_{profile}"])

    run([python, "-m", "hapinn", "report"])


if __name__ == "__main__":
    main()
