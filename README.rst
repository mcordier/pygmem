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

See the `project roadmap <ROADMAP.md>`_ for planned changes.
