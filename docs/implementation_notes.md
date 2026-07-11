# Implementation Notes

This reproduction follows the paper as closely as possible from the published text only. The following details were not specified clearly in the paper and are fixed here as explicit defaults:

- `HA` adaptive candidate ratio: `|S0| / Nr = 1.0`
- `HA` top-residual ratio: `m1 / Nr = 0.5`
- `HA` random refill ratio: `m2 / Nr = 0.5`
- `RAD` defaults: `k = 1.0`, `c = 1.0`
- `RAD` dense candidate pool: `min(100 * Nr, 100000)`
- feature embedding:
  - each coordinate is embedded independently
  - learned Fourier features with `fourier_dim = 8`
  - Taylor terms through cubic order
- loss aggregation:
  - all terms use mean squared error over their point sets
  - loss weights default to `1.0` unless a config overrides them

## Problem-specific notes

- `Burgers` and `Helmholtz` use the hard-constraint formulations stated in the paper, so no separate boundary or initial loss terms are applied in the default configs.
- The paper does not provide a closed-form evaluation expression for the Burgers benchmark. This project uses a high-resolution method-of-lines reference solution built with `scipy.integrate.solve_ivp` for evaluation and plotting.
- `depth` is implemented as the number of hidden layers in the MLP.
- For `inverse_poisson_1d`, the loss weights are highly sensitive. The base config keeps the paper-faithful neutral assumption (`1.0` for all terms), while [inverse_poisson_1d_weighted.yaml](../configs/inverse_poisson_1d_weighted.yaml) captures one exploratory weighting profile used in follow-up diagnosis.

## Reproduction workflow

- First run shortened smoke experiments to confirm optimization, gradients, and resampling all behave as expected.
- Then run the paper-sized training configs with multiple methods and seeds.
- Finally aggregate `metrics.json` files across seeds to compute mean and `95% CI`.

## Current findings

The latest status and seed-0 diagnostics are tracked in [reproduction_status.md](reproduction_status.md).
