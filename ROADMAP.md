# PyGmem 0.3 — four pull requests

Start from `master`. Keep related fixes, tests and examples in the same PR, with atomic commits. Reuse existing code where it passes the new checks. Introduce modules as the two public interfaces need them.

| Order | Branch | Deliverable | Review check |
| --- | --- | --- | --- |
| 1 | `build/modernize` | Package the existing library with uv and pyproject.toml. Include CI, Ruff, pytest and contribution conventions. Adapt relevant prediction tests and fixes from [PR #2](https://github.com/mcordier/pygmem/pull/2) with attribution. | Install the wheel outside the checkout. Fit and predict with GMEM on Python 3.12 and 3.13. Check row order and input immutability. |
| 2 | `feat/mixed-model` | Expose `MixedModel("weight ~ week + (1 + week | id)", family="gaussian")`. Reuse the pilot's Gaussian calculations for partial pooling. Handle unequal group sizes, per-row labels and new groups. | Compare ML estimates and conditional predictions with statsmodels on the same design. Test short histories and no history. |
| 3 | `feat/neural-mixed-model` | Expose `NeuralMixedModel(encoder=..., effects=..., decoder=..., family=...)`. Share group handling with MixedModel. Register PyTorch layers, train with explicit Gaussian, Poisson and Bernoulli objectives and document the inference method for each supported combination. | Verify gradients, group routing and prediction equality after loading into a fresh instance. Check agreement between interfaces for equivalent linear models. |
| 4 | `docs/experiments` | Run the synthetic and ratWeight notebooks through the public package. Include architecture comparisons, migration notes and reproducible figures for the article. | Hold out individuals and future observations. Report seeds, uncertainty, limitations and the shared network with last-residual correction alongside the mixed models. |

Write user-facing examples with each interface. Keep exploratory results distinct from independent validation. The article follows the experiments.
