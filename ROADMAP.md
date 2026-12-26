# PyGmem 0.4 — variational random effects

One branch, `feat/variational-effects`, based on 0.3. Keep point estimation as the default. Keep the network weights deterministic and the same encoder, projection and decoder for both estimators.

| Step | Scope | Acceptance check |
| --- | --- | --- |
| 1. Estimation | Gaussian, Poisson and Bernoulli observations. Fit diagonal Gaussian posteriors per label, with fixed or learned Gaussian scales per factor or coefficient. | Check the negative ELBO against a closed form, including gradients. Preserve free coefficients, custom criteria, checkpoints and both training schedules. |
| 2. Prediction | Inspect priors and posteriors. Keep `predict` deterministic. Integrate over effects and observation noise in `predictive`. | Check known and unseen labels, crossed slopes, repeated labels and nonlinear responses. |
| 3. Experiment | Compare individual curves with different history lengths and plot both uncertainty sources. | Recover known variances on a seeded simulation, compare with exact Gaussian inference and measure coverage on withheld data. Run all notebooks against the installed package. |

Keep temporal dependence, full covariance and amortized inference out of this first implementation.

## PyGmem 0.3 — merged pull requests

Start from `master`. Keep related fixes, tests and examples in the same PR, with atomic commits. Reuse existing code where it passes the new checks. Introduce modules as the two public interfaces need them.

| Order | Branch | Deliverable | Review check |
| --- | --- | --- | --- |
| 1 | `build/modernize` | Package the existing library with uv and pyproject.toml. Include CI, Ruff, pytest and contribution conventions. Adapt relevant prediction tests and fixes from [PR #2](https://github.com/mcordier/pygmem/pull/2) with attribution. | Install the wheel outside the checkout. Fit and predict with GMEM on Python 3.12 and 3.13. Check row order and input immutability. |
| 2 | `feat/mixed-model` | Expose `MixedModel("weight ~ week + (1 + week | id)", family="gaussian")`. Reuse the pilot's Gaussian calculations for partial pooling. Handle unequal group sizes, per-row labels and new groups. | Compare ML estimates and conditional predictions with statsmodels on the same design. Test short histories and no history. |
| 3 | `feat/neural-mixed-model` | Expose `NeuralMixedModel(encoder=..., effects=..., decoder=..., family=...)`. Share group handling with MixedModel. Register PyTorch layers, train with explicit Gaussian, Poisson and Bernoulli objectives and document the inference method for each supported combination. | Verify gradients, group routing and prediction equality after loading into a fresh instance. Check agreement between interfaces for equivalent linear models. |
| 4 | `docs/experiments` | Run the synthetic and ratWeight notebooks through the public package. Include architecture comparisons, migration notes and reproducible figures. | Hold out individuals and future observations. Report seeds, uncertainty, limitations and the shared network with last-residual correction alongside the mixed models. |

Write user-facing examples with each interface. Keep exploratory results distinct from independent validation.
