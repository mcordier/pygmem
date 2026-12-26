# Personalization experiments

From the repository root, run `uv run --locked --group notebooks python notebooks/run.py`.
Each notebook runs in its own kernel and writes an executed copy to
`notebooks/executed/`. The cells use one CPU thread. The tables below come from
Python 3.13.5, PyTorch 2.16.0 CPU, NumPy 2.5.5 and pandas 3.1.2.

## [Growth curves](01_growth.ipynb)

On a correctly specified Gaussian simulation the fitted model reaches 0.236 RMSE
on 100 new trajectories after eight measurements. The oracle reaches 0.235
and the shared mean alone reaches 0.753. Seed 29 generates the data and seed 18
initializes the network.

The real-data pilot uses the repository's `examples/data/ratWeight.csv`. The two
incomplete trajectories are excluded. Split 158 animals into five folds with
seed 51. Use the first eight observations per held-out animal to forecast weeks
9 through 14. Weight standardization uses the training animals in each fold.
The linear mixed baseline uses the same fixed optimization budget as the networks.

| Predictor | RMSE | MAE |
| --- | ---: | ---: |
| Last weight | 37.22 | 30.21 |
| Shared network | 34.04 | 26.53 |
| Linear mixed | 26.71 | 19.70 |
| Network with random intercept | 19.76 | 14.49 |
| Network with random intercept and slope | 17.56 | 10.94 |
| Network with saturating slope | 16.13 | 9.96 |
| Shared network plus last residual | 12.84 | 8.70 |

Adding the last observed residual to the shared curve beats the intercept
and slope model by 4.72 RMSE units. A paired bootstrap over animals gives
a 95% interval of 1.17 to 8.09 for this difference, conditional on the fitted
models. The saturating slope was added after examining the pilot results.
One partition cannot measure sensitivity to retraining or establish external validity.

## [Latent personalization](02_personalization.ipynb)

Simulate Poisson counts with subject-specific phase shifts. Average the mean
negative log likelihood over five datasets (seeds 10–14), with standard
deviation across trials. Lower is better. The known-subject task holds out
every fourth time point. The other task holds out all observations of 20 subjects.

| Effect location | Known subjects | Unseen subjects |
| --- | ---: | ---: |
| None | 2.083 ± 0.091 | 2.054 ± 0.178 |
| Log-rate intercept | 1.982 ± 0.065 | 2.053 ± 0.177 |
| Before the hidden activation | 1.691 ± 0.053 | 2.096 ± 0.194 |

The latent model benefits from subject history on this simulator. It has more
parameters and the simulator favors horizontal shifts. With zero history it shows
no clear improvement. The unseen predictions set shifts to zero and do not
integrate over the latent distribution.
