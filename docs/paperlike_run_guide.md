# Paperlike Results Usage Guide

## 1. What this guide is for

This guide tells you how to reproduce the current `paperlike` result board that is already configured in this workspace.

There are two modes:

- Fast path:
  Re-export the current `paperlike` board from the existing artifact directories already stored in this workspace.
- Full path:
  Re-run the paper experiments first, then export and package the final board.

## 2. Fastest way to regenerate the current board

If the current workspace already contains the artifact directories such as:

- `artifacts/`
- `artifacts_fig5/`
- `artifacts_fig6a/`
- `artifacts_fig6b/`
- `artifacts_fig7/`
- `artifacts_fig9_paperlike/`
- `artifacts_fig10_paperlike/`
- `artifacts_fig11/`
- `artifacts_fig12/`
- `artifacts_fig14/`
- `artifacts_fig15/`
- `artifacts_diag/`

then you can directly run:

```bash
python3 -m hapinn release --package-name 2026-04-16_paperlike_trendfixed
```

This command will do three things:

1. Re-export `fig4` to `fig15` into `output/figures_paperlike/`
2. Refresh `output/reproduction_report.md`
3. Package the outputs into:

```text
output/best_results_2026-04-16_paperlike_trendfixed/
output/best_results_2026-04-16_paperlike_trendfixed.zip
```

By default it also refreshes and includes `paperfaithful` reference figures in the package.

If you only want the `paperlike` deliverable and do not want to include the `paperfaithful` backup set:

```bash
python3 -m hapinn release \
  --package-name 2026-04-16_paperlike_only \
  --skip-paperfaithful
```

## 3. If you only want to regenerate one figure

Example: regenerate `fig6`

```bash
python3 -m hapinn paper-figures fig6 --profile paperlike --output-dir output/figures_paperlike
```

Example: regenerate `fig13`

```bash
python3 -m hapinn paper-figures fig13 --profile paperlike --output-dir output/figures_paperlike
```

## 4. If you only want to refresh the report

```bash
python3 -m hapinn report
```

## 5. Full path from scratch

If you want to regenerate the underlying experiment artifacts first, run:

```bash
python3 -m hapinn full-pipeline
```

This is the expensive path. It will:

- run the configured figure sweeps
- prepare inverse-problem artifacts
- export figure directories
- export tables
- refresh the reproduction report

After that, re-package the final board with:

```bash
python3 -m hapinn release --package-name fresh_full_pipeline
```

## 6. Where the final outputs land

Main final board:

```text
output/figures_paperlike/
```

Reference exact-trace board:

```text
output/figures_paperfaithful/
```

Report:

```text
output/reproduction_report.md
```

Packaged deliverable:

```text
output/best_results_<package-name>/
output/best_results_<package-name>.zip
```

## 7. Important note about how the current board is defined

The current `paperlike` board is not just “plot the latest artifact blindly”.

It is controlled by:

```text
configs/paper_reproduction_profiles.yaml
```

That file defines:

- which artifact root each figure uses
- method-specific source overrides for some figures
- paper-trend proxy curves for the sweep figures that were under-specified or unstable

So if you want to understand why a figure looks the way it does, check the corresponding `fig*` entry in that profile file.
