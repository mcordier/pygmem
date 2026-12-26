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
Each model uses the same shared weight penalty of 0.01.

| Effect location | Known subjects | Unseen subjects |
| --- | ---: | ---: |
| None | 2.0829 ± 0.0914 | 2.0539 ± 0.1778 |
| Log-rate intercept | 1.9819 ± 0.0651 | 2.0531 ± 0.1770 |
| Before the hidden activation | 1.6906 ± 0.0535 | 2.0935 ± 0.1908 |

The latent model benefits from subject history on this simulator. It has more
parameters and the simulator favors horizontal shifts. With zero history it shows
no clear improvement. The unseen predictions set shifts to zero and do not
integrate over the latent distribution.

### Opposite slopes and training order

The second half of the personalization notebook fits two noiseless groups
with opposite slopes. Hold out every fourth point in each group and report
mean RMSE ± sample standard deviation over five initializations (seeds 7–11).
All models start from the same shared scalar projection for a given seed.
Both schedules use Adam with a learning rate of 0.03 and 400 updates per
parameter block.

| Group effect | Joint | Alternating |
| --- | ---: | ---: |
| Intercept | 0.60553 ± 0.00000 | 0.60562 ± 0.00014 |
| Slope | 0.02892 ± 0.00009 | 0.02891 ± 0.00009 |
| Affine | 0.02892 ± 0.00009 | 0.03068 ± 0.00276 |

The slope term lets the lines cross. The two schedules give similar
errors for that model. Joint training uses 400 forward passes and
alternating training uses 800. The comparison covers one controlled
problem and the initialization varies while the observations stay fixed.
