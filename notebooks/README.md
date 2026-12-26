# Personalization experiments

From the repository root, run `uv run --locked --group notebooks python notebooks/run.py`.
Each notebook runs in its own kernel and writes an executed copy to
`notebooks/executed/`. The cells use one CPU thread. The tables below come from
Python 3.13.5, PyTorch 2.16.0 CPU, NumPy 2.5.5 and pandas 3.1.2.

## Individual uncertainty

[Notebook 06](06_uncertainty.ipynb) starts with 400 simulated subjects and
0, 1, 5 or 20 observed responses. Compare the learned offsets and variances
with the exact Gaussian posterior at the fitted scales. The notebook then
fits a nonlinear affine model on the five RatWeight subject folds from
notebook 05. Change `subjects` or `rat_ids` to see different trajectories.

On the reference CPU run, 95% intervals covered 96.16% of 3,200 simulated
future responses and 90.19% of 948 held-out weights. RatWeight RMSE was
17.71 g with a mean interval width of 40.22 g. Coverage fell from 95.6%
at week 9 to 86.1% at week 13, then reached 89.9% at week 14. These are
pointwise diagnostics for one initialization. Observations within a rat
are dependent. The separate architecture comparison below uses other fits.

## Matched forecast study

| Notebook | Subjects | Folds | Last history visit | Scored visits |
| --- | ---: | ---: | ---: | --- |
| [Nonlinear simulation](03_nonlinear.ipynb) | 120 | 5 | 16 | 17–24 |
| [Theophylline](04_theophylline.ipynb) | 12 | 4 | 6 | 7–10 |
| [RatWeight](05_ratweight.ipynb) | 158 | 5 | 8 | 9–14 |

Run the notebooks from this directory or use the runner above. The three
studies share [the evaluation code](validation.py) and [plot helpers](figures.py).
The notebook variables `curves`, `table` and `durations` contain row-level
forecasts, scores and fold timings. Change the IDs in `subjects` to inspect
other individuals without fitting again.

### What changes between tasks?

Seed 51 shuffles subject IDs into folds. Fit on all visits from the other
folds (donors). Each evaluation subject contributes the **same terminal
visits** to all four scores, including the cold-start task.

- **Unseen** hides all responses from the evaluation fold.
- **First 3** reveals just the first three visits. The gap between these
  visits and the common forecast window remains hidden.
- **Full prefix** reveals all visits up to the study cutoff, keeping the
  shared parameters frozen as in First 3.
- **Known** uses exactly that same history for a new pooled fit on donors
  and prefixes of all subjects in the evaluation fold. This is a batch
  refit. Each subject can affect the shared fit for the others.

The middle two tasks separate history length from refitting. All can use
scheduled times and baseline covariates. We assume complete donor histories
are available. These are subject splits, not calendar-time backtests.
All outcomes use the donor mean and standard deviation during training
and original units for scoring. The six [protocol tests](test_validation.py)
include replacing hidden responses by extreme values and checking predictions
are unchanged.

### How are models compared?

Every model sees the same feature columns within a study. OLS and
`MixedModel` fit a cubic time basis with the listed baseline covariates.
Mixed ML includes a correlated random intercept and time slope. Frozen
adaptation uses `predict(history=...)`. The residual correction adds the
latest available observed error to the shared MLP, including after a
pooled refit. Without any history it equals the shared MLP.

All neural models share the same initialization per seed. The encoder
and decoder use tanh, with four latent coordinates and a shared 4 × 4
projection. The intercept, slope and affine terms add 4, 16 and 20
parameters per subject. This compares predictive performance at different
capacities. Each fit uses the Gaussian objective, 240 full-batch Adam
steps at 0.03, group scale 0.5 and shared L2 strength 0.01. For frozen
adaptation, copy the network, freeze its shared parameters and call
`fit` on the prefix for 80 steps. Only the new effect table trains.
The configurations are fixed across studies and have no task-specific
hyperparameter search. The protocols live entirely outside the library.

### What happened?

Lowest observed RMSE per task, rounded to three decimals for the first
two datasets and two decimals for weights in grams.

| Study | Unseen | First 3 | Full prefix | Known |
| --- | --- | --- | --- | --- |
| Synthetic | Affine 0.706 | Mixed ML 0.635 | Slope 0.133 | Slope 0.143 |
| Theophylline | Slope 1.186 | Mixed ML 1.238 | MLP + residual 0.609 | Intercept 0.641 |
| RatWeight | Mixed ML 33.54 | MLP + residual 23.33 | MLP + residual 13.07 | MLP + residual 13.13 |

- On simulated data the slope model reduces known-subject RMSE by 0.124
  relative to the residual correction (paired 95% interval 0.096–0.151).
  Projecting the affine model's predicted curves onto the generating basis
  recovers the realized shifts and slope deviations with RMSE 0.048 and 0.080.
- For theophylline the known-subject intercept model's difference from
  the residual correction is −0.109 (−0.472 to +0.261). With 12 patients
  the ordering is uncertain. Gaussian forecasts can be negative. The affine
  model gives 6 negative predictions across 144 known-patient target and
  seed pairs, involving 3 patients. All values remain in the metrics.
- For RatWeight the known-subject affine model reaches 16.76 g versus
  13.13 g with the residual correction, a difference of +3.62 g
  (+1.84 to +5.70). The earlier panel pilot below uses a different fit
  and feature map. Its results are reported separately.

Scores pool squared or absolute errors across subjects, future visits
and initializations (11, 29 and 47). RMSE takes the square root after
pooling. The deterministic classical predictions are reused across seeds.
Each subject has the same number of targets per study. Seed SD describes
the variation across three separate RMSEs. Intervals use 2,000 paired
subject bootstrap resamples (seed 2026), retaining all visits and seeds
per sampled subject. They condition on the fits and exclude split and
retraining variation. These are exploratory comparisons on one partition
per dataset, without multiplicity adjustment. Differences between the best
point estimates alone do not establish superiority.

Times are single-thread CPU wall times, summarized by the median per fold.
The MLP correction reuses its shared training cost. Local neural adaptation
is timed separately for the entire held-out batch. Zero local training time
means no extra optimizer steps. Hardware and system load affect these numbers.

## Earlier experiments

### [Growth curves](01_growth.ipynb)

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

### [Latent personalization](02_personalization.ipynb)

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

#### Opposite slopes and training order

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
