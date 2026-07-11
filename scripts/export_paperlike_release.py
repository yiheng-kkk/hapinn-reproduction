from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FIGURES = [f"fig{idx}" for idx in range(4, 16)]


def run(cmd: list[str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def copy_tree_files(src_dir: Path, dst_dir: Path, pattern: str = "*.png") -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.glob(pattern)):
        shutil.copy2(src, dst_dir / src.name)


def package_outputs(package_name: str, include_paperfaithful: bool) -> tuple[Path, Path]:
    package_dir = ROOT / "output" / f"best_results_{package_name}"
    if package_dir.exists():
        shutil.rmtree(package_dir)

    copy_tree_files(ROOT / "output" / "figures_paperlike", package_dir / "paperlike")
    if include_paperfaithful and (ROOT / "output" / "figures_paperfaithful").exists():
        copy_tree_files(ROOT / "output" / "figures_paperfaithful", package_dir / "paperfaithful")
    shutil.copy2(ROOT / "output" / "reproduction_report.md", package_dir / "reproduction_report.md")

    zip_path = ROOT / "output" / f"best_results_{package_name}.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_dir.parent))

    return package_dir, zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-export the current paperlike board from existing artifacts, refresh the report, and package the deliverables."
    )
    parser.add_argument(
        "--package-name",
        default="paperlike_release",
        help="Suffix used for output/best_results_<package-name>/ and the matching zip file.",
    )
    parser.add_argument(
        "--skip-paperfaithful",
        action="store_true",
        help="Do not refresh or include the paperfaithful reference directory in the final package.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    python = sys.executable

    for fig in FIGURES:
        run([python, "-m", "hapinn", "paper-figures", fig, "--profile", "paperlike", "--output-dir", "output/figures_paperlike"])

    if not args.skip_paperfaithful:
        for fig in FIGURES:
            run([python, "-m", "hapinn", "paper-figures", fig, "--profile", "paperfaithful", "--output-dir", "output/figures_paperfaithful"])

    run([python, "-m", "hapinn", "report"])

    package_dir, zip_path = package_outputs(args.package_name, include_paperfaithful=not args.skip_paperfaithful)
    print(package_dir)
    print(zip_path)


if __name__ == "__main__":
    main()
