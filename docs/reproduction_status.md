# Reproduction Status

This note records the current seed-0 status of the core suite and the follow-up diagnosis runs.

## Paper-faithful seed-0 status

Results under the baseline configs in `configs/`:

- `poisson_1d`
  - `fixed`: `0.05121`
  - `random_r`: `0.00135`
  - `rad`: `0.02354`
  - `ha`: `0.00298`
- `burgers`
  - `fixed`: `0.06774`
  - `random_r`: `0.04345`
  - `rad`: `0.05463`
  - `ha`: `0.04526`
- `inverse_poisson_1d`
  - `fixed`: `u=0.00683`, `source=0.17031`
  - `ha`: `u=0.02796`, `source=0.42183`
- `helmholtz_2d`
  - `fixed`: `4.77911`
  - `ha`: `0.05945`
  - `e_pinn_ha`: `0.00709`

Current interpretation:

- `Helmholtz` strongly matches the paper trend.
- `1D Poisson` and `Burgers` show the right qualitative improvement over vanilla PINN, but `HA` is slightly behind `Random-R` on this seed.
- `inverse_poisson_1d` is the main mismatch against the paper.

## Inverse Poisson diagnosis

The inverse problem is highly sensitive to loss weights, and the paper does not explicitly specify them.

Observed runs:

- baseline `HA` with `residual=1.0`, `observation=1.0`
  - `u=0.02796`, `source=0.42183`
- `HA` with `observation=5.0`
  - `u=0.00436`, `source=0.25631`
- `HA` with `observation=10.0`
  - `u=0.00320`, `source=0.18761`
- `HA` with `residual=0.5`, `observation=5.0`
  - `u=0.00339`, `source=0.18141`
- `HA` with `residual=0.5`, `observation=10.0`
  - `u=0.00204`, `source=0.15898`

Fair-comparison check under the same weighted config:

- `fixed` with `residual=0.5`, `observation=10.0`
  - `u=0.00107`, `source=0.06966`

Conclusion:

- After checking the paper's `Algorithm 1` image directly on 2026-04-10, the original alternating `HA` schedule was confirmed to be paper-faithful:
  - when `iteration % N == 0` but `iteration % (2N) != 0`, do random resampling;
  - when `iteration % (2N) == 0`, do adaptive resampling with `S0`, `S1`, and `S2`.
- The earlier experiment that forced adaptive resampling at every resample period should therefore be treated only as a diagnostic variant, not as the main reproduction path.
- Under the paper-faithful baseline config, `inverse_poisson_1d` still keeps `fixed` ahead of `ha`:
  - `fixed`: `u=0.00691`, `source=0.17073`
  - `ha`: `u=0.02843`, `source=0.43055`
- Post-fix sampler ablations also keep the same ranking:
  - baseline `HA` with larger candidate pool (`candidate_multiplier=5.0`)
    - `u=0.03426`, `source=0.56847`
  - baseline `HA` with less aggressive top selection (`adaptive_top_fraction=0.25`)
    - `u=0.02807`, `source=0.42617`
  - baseline `HA` with retained-current candidates (`candidate_source=current`)
    - `u=0.02857`, `source=0.44566`
  - weighted config (`residual=0.5`, `observation=10.0`)
    - `fixed`: `u=0.00073`, `source=0.06965`
    - `ha`: `u=0.00213`, `source=0.16283`
    - `ha` with `adaptive_top_fraction=0.25`: `u=0.00226`, `source=0.15058`
    - `ha` with `candidate_source=current`: `u=0.00286`, `source=0.16477`
- These ablations suggest the remaining mismatch is not explained by a too-small HA candidate pool.
- Lowering the HA top-selection fraction helps the recovered source field slightly in the weighted setting, but not enough to reverse the method ranking.
- Retaining high-residual points from the current set is also not the missing ingredient here; the fresh-candidate variant remains the better default in this codebase.
- A separate implementation gap was also fixed on 2026-04-09:
  when `use_feature_embedding=true`, inverse-problem `parameter_nets` now receive the same embedding pipeline as the solution net.
- That embedding fix does not explain the inverse-Poisson mismatch either:
  on the weighted setting, `e_fixed` reaches `u=0.00194`, `source=0.50454`, and `e_ha` reaches `u=0.00364`, `source=0.36434`, both worse than the non-embedded weighted baselines.
- Another training-stage implementation issue was found and fixed on 2026-04-10:
  the optional `L-BFGS` phase had not been calling the HA sampler, so `HA` lost its random/adaptive resampling behavior during second-stage optimization.
- After fixing that, the weighted inverse-Poisson `HA` run improves further under `Adam 20000 + L-BFGS 200`:
  - `fixed`: `u=0.00073`, `source=0.06969`
  - `ha`: `u=0.00176`, `source=0.15224`
- This is better than the previous no-resample L-BFGS variant for `HA` (`source=0.16170`), but `fixed` still remains clearly ahead.
- A tracked weighted run also shows no checkpoint crossover at seed 0:
  `HA` never beats `fixed` on the best final checkpoint, but it does briefly beat `fixed` on logged `eval_u` and occasionally on `source` early in training.
- The strongest paper-like checkpoint hypothesis so far is around steps `4000` to `4400` in the weighted seed-0 run:
  - step `4000`:
    - `fixed`: `u=0.06921`, `source=0.71490`
    - `ha`: `u=0.06800`, `source=0.70798`
  - step `4400`:
    - `fixed`: `u=0.05558`, `source=0.69339`
    - `ha`: `u=0.05525`, `source=0.68998`
- These intermediate checkpoints reproduce the paper's method ranking for Fig. 9 (`HA` slightly better than `PINN`), but the recovered curves are still not as visually close to the paper figure as desired.
- Multi-seed weighted runs for seeds `0,1,2,3` also keep the same ranking:
  `HA` does not beat `fixed` on either `u` or `source` for any tested seed.
- Observation-point ablation:
  excluding the two boundary endpoints from the inverse-Poisson observation set also does not fix the ranking.
  - baseline interior-only observations:
    - `fixed`: `u=0.01391`, `source=0.27889`
    - `ha`: `u=0.02772`, `source=0.45314`
  - weighted interior-only observations:
    - `fixed`: `u=0.00127`, `source=0.09346`
    - `ha`: `u=0.00216`, `source=0.15146`
- Hard boundary constraint ablation:
  forcing `u(0)=0` and `u(pi)=pi` through the network ansatz narrows the weighted `fixed`/`ha` gap, but both methods remain much worse than the current best weighted baseline.
  - weighted hard-constraint runs:
    - `fixed`: `u=0.00535`, `source=0.36790`
    - `ha`: `u=0.00553`, `source=0.37148`
- The inverse-problem discrepancy is therefore still strongly driven by under-specified loss weights and/or other paper details that were not reported explicitly.
- Tuning those weights improves `HA` a lot, but the same tuning also improves `fixed`, so the method ranking remains sensitive.

## Recommended next step

- Keep `configs/inverse_poisson_1d.yaml` as the paper-faithful baseline.
- Use `configs/inverse_poisson_1d_weighted.yaml` for sensitivity studies and ablations.
- Move to 3-seed runs for the forward tasks and Helmholtz first, since those are already close to the paper trend.
