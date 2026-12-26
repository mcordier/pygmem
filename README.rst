PyGmem
======

PyGmem fits shared and group-specific predictors with PyTorch. The original
``GMEM`` estimator learns one set of coefficients per group. It does not
estimate a population covariance.

Installation
------------

Use Python 3.12 or newer. From the repository root, install with
``python -m pip install .`` or run ``uv sync --locked`` for development.
See `CONTRIBUTING.md <CONTRIBUTING.md>`_ for local checks.

Gaussian mixed models
---------------------

Fit a random intercept and correlated slope per rat, using a shared effect
for gender. The fit maximizes the marginal likelihood (ML). For comparison
with statsmodels, use ``reml=False``.

.. code-block:: python

    import pandas as pd
    from pygmem import MixedModel

    rats = pd.read_csv("examples/data/ratWeight.csv")
    train = rats[rats.week <= 8]
    future = rats[rats.week > 8]
    model = MixedModel("weight ~ week + gender + (1 + week | id)").fit(train)
    print(model.summary())
    predictions = model.predict(future)

Use trusted formulas only. Patsy evaluates the design expressions. Put one
random term last, such as ``(1 | id)``. The model accepts unbalanced groups
and requires finite numeric responses and complete design columns.

``model.covariance_`` is the estimated random-effect covariance.
``predict`` uses conditional means for known groups. New groups start at
the population mean. Provide extra labeled rows with ``history=...`` to
adapt predictions without refitting. Training observations already count
towards the history. Use ``population=True`` to ignore all group effects.

Neural mixed models
-------------------

Add group-specific shifts between two PyTorch modules. The grouping factors
can be crossed. Here each subject belongs to one site.

.. code-block:: python

    import torch
    from torch import nn
    from pygmem import NeuralMixedModel, RandomEffect

    torch.manual_seed(7)
    x = torch.linspace(-1, 1, 80).reshape(-1, 1)
    groups = {"patient": ["a", "b", "c", "d"] * 20, "site": [2, 2, 7, 7] * 20}
    y = torch.poisson(torch.exp(x[:, 0]))
    net = NeuralMixedModel(
        encoder=nn.Sequential(nn.Linear(1, 8), nn.Tanh()),
        effects=[RandomEffect("patient", dim=8), RandomEffect("site", dim=8)],
        decoder=nn.Linear(8, 1),
        family="poisson",
    )
    net.fit(x, y, groups)
    rates = net.predict(x, groups)

Use one-dimensional targets and an encoder of output shape (rows, dim).
Move the whole model to the input device and dtype before fitting.
The built-in full-batch optimizer estimates conditional modes with independent
Gaussian penalties on the shifts. Set the prior standard deviation with
``RandomEffect(..., scale=...)``. Each fit resets shifts and reuses network weights.

Supported families are ``gaussian`` (unit variance), ``poisson`` (log link) and
``bernoulli`` (logit link). Calling the module returns raw scores. Prediction
applies the inverse link. Unseen labels get zero shifts, which generally
differs from integrating over a random effect with a nonlinear link.
Save the state dict and load it into the same architecture to restore both
weights and label mappings.

For Gaussian trajectories on a common time grid, ``GaussianPanel(q)`` provides
a separate, exact marginal loss. Pass residuals of shape (groups, times)
and a shared design of shape (times, q). Train the loss module's covariance
parameters alongside the mean network. Its ``forecast`` method conditions
on an observed prefix of each trajectory.

Original GMEM API
-----------------

Use integer group IDs from zero to ``n_groups - 1``. The same IDs must
identify the same groups at training and prediction time.

.. code-block:: python

    import pandas as pd
    from pygmem.gmem import GMEM

    data = pd.DataFrame({"week": [1, 2, 1, 2], "weight": [2, 3, 5, 7]})
    groups = [0, 0, 1, 1]
    model = GMEM(n_X=1, n_Z=1, n_groups=2)
    model.fit(data, ["week"], ["week"], groups, "weight", epochs=10, save_model=False)
    predictions = model.predict(data, ["week"], ["week"], groups)

The original examples use relative paths and write to ``model_dir`` by default.
Run them from a separate directory containing a link to ``examples/data``.

See the `reproducible experiments <notebooks/README.md>`_ for synthetic and longitudinal comparisons.

Migration from 0.2
------------------

The legacy fit now optimizes fixed and group parameters jointly. Check
learning rates when reproducing earlier experiments. Custom criteria
receive predictions and targets. Previously ignored validation arguments
raise an error. Use ``predict`` on a separate validation set instead.
The internal alternating training helpers have been retired.

Old nonlinear checkpoints omitted encoder and decoder weights. They cannot
restore the learned function and must be retrained. Loading now reports
missing keys. New checkpoints include these layers.
