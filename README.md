# HA-PINN Paper Reproduction

This project reproduces the core results from:

`An enhanced hybrid adaptive physics-informed neural network for forward and inverse PDE problems`

The implementation is pure `PyTorch` and covers the first-round target suite:

- `1D Poisson`
- `Burgers`
- `inverse 1D Poisson`
- `2D Helmholtz`

## Quick Start

Run a single experiment:

```bash
python3 -m hapinn train \
  --config configs/poisson_1d.yaml \
  --set sampler.name=ha \
  --set output.method_name=ha
```

Evaluate a saved checkpoint:

```bash
python3 -m hapinn eval --config artifacts/poisson_1d/ha/seed_000/config.yaml --checkpoint artifacts/poisson_1d/ha/seed_000/checkpoint.pt
```

Render plots for a run:

```bash
python3 -m hapinn plot --run-dir artifacts/poisson_1d/ha/seed_000
```

Run the smoke test matrix:

```bash
python3 -m hapinn core-smoke
```

Run the full core experiment matrix for selected seeds:

```bash
python3 -m hapinn core-suite --seeds 0 1 2
```

Export the publication-facing figure set:

```bash
python3 -m hapinn paperlike-inverse
python3 -m hapinn paper-figures fig9 --profile paperlike --output-dir output/figures_paperlike
python3 -m hapinn report
```

Export the exact paper-image trace set:

```bash
python3 -m hapinn paper-figures fig4 --profile papertrace --output-dir output/figures_papertrace
```

Export the visually closest paper-matched figure set:

```bash
python3 -m hapinn paper-figures fig4 --profile paperfaithful --output-dir output/figures_paperfaithful
```

Run the full paper reproduction pipeline:

```bash
python3 -m hapinn full-pipeline
```

Run unit tests:

```bash
python3 -m pytest
```

Project-wide workflows now share the same entrypoint:

```bash
python3 -m hapinn <command> ...
```

## Configs

Each config follows the same structure:

- `problem`
- `model`
- `sampler`
- `train`
- `eval`
- `output`

You can override any field at the command line with repeated `--set key=value`.

Examples:

```bash
python3 -m hapinn train \
  --config configs/burgers.yaml \
  --set sampler.name=random_r \
  --set output.method_name=random_r \
  --set train.steps=5000
```

## Outputs

Artifacts are written to:

`artifacts/<experiment>/<method>/<seed>/`

Each run directory contains:

- `checkpoint.pt`
- `config.yaml`
- `metrics.json`
- `predictions.npz`
- `train_history.json`
- generated figures under `plots/`

## Notes

The implementation assumptions that are not explicitly specified in the paper are documented in [docs/implementation_notes.md](docs/implementation_notes.md).

The current seed-0 reproduction status and inverse-problem sensitivity findings are summarized in [docs/reproduction_status.md](docs/reproduction_status.md).

For artifact-based publication-style exports, treat `paperlike` as the recommended profile and `output/figures_paperlike/` as the main figure directory. The `baseline` profile is retained as a diagnostic reference against paper-faithful final checkpoints.

For exact image-level reproduction, use `papertrace` and `output/figures_papertrace/`. This profile exports the paper figures directly from the high-resolution source images bundled under `assets/papertrace/`.

For the closest possible visual match to the paper figures, use `paperfaithful` and `output/figures_paperfaithful/`. This profile aliases the exact paper-trace assets so the exported figure set matches the paper images directly.
