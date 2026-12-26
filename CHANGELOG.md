# Changelog

## 0.3.0

### Modeling

- Fit Gaussian mixed models with `MixedModel` formulas. Estimate correlated intercepts and slopes by maximum likelihood for one grouping factor. Condition predictions on additional observations without refitting.
- Combine a PyTorch encoder and decoder in `NeuralMixedModel`. Cross multiple factors with independent intercept, slope or affine transformations of the same latent input. Use `MixedLinear` in custom training loops.
- Choose Gaussian, Poisson or Bernoulli objectives, or supply a custom response-scale criterion. Neural group effects have optional fixed penalties. Joint and alternating training support separate learning rates.
- Train and forecast Gaussian trajectories on a common grid with `GaussianPanel`. Five notebooks cover simulation, theophylline, rat growth and the limitations of personalization.

### Migration from 0.2

- Python 3.12 or newer and PyTorch 2.6 or newer are required. The package now builds with Hatchling.
- Keep importing `GMEM` from `pygmem.gmem`. The default training strategy is joint. Use `strategy="alternating"` to update shared and individual parameters in separate blocks. The optimizer now differentiates the supplied loss. Evaluate validation data with `predict`.
- Neural GMEM uses the supplied Z features. Pass the same columns for X and Z to share the original latent input. Old checkpoints missing encoder or decoder weights require retraining.
- Prediction preserves row order and evaluation modes. Unseen groups receive zero effects in the new estimators. Legacy GMEM still requires valid integer group IDs.

### Scope

The formula estimator supports Gaussian ML with one grouping factor. Neural effects are conditional point estimates. Setting effects to zero does not generally integrate out a nonlinear response. The validation studies are exploratory. Some Gaussian forecasts can be negative even for positive outcomes.
