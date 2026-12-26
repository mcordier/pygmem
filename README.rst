PyGmem
======

PyGmem fits shared and group-specific predictors with PyTorch. Use
``MixedModel`` for Gaussian formulas, ``NeuralMixedModel`` for crossed latent
effects and ``GaussianPanel`` for trajectories on a common time grid.
See the `changelog <https://github.com/mcordier/pygmem/blob/master/CHANGELOG.md>`_
for the 0.3.0 release and migration notes.

Installation
------------

Use Python 3.12+ and PyTorch 2.6+. From the repository root, install with
``python -m pip install .`` or run ``uv sync --locked`` for development.
See `CONTRIBUTING.md <https://github.com/mcordier/pygmem/blob/master/CONTRIBUTING.md>`_ for local checks.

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

An encoder produces a feature vector ``h`` per observation. Each group can
have an intercept ``b``, a full slope matrix ``B``, or both. Every factor sees
the same ``h``. Here the decoder receives
``W h + c + B_patient h + b_patient + b_site``.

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
        projection=nn.Linear(8, 4),
        effects=[
            RandomEffect("patient", kind="affine", scale=0.4),
            RandomEffect("site", kind="intercept"),
        ],
        decoder=nn.Linear(4, 1),
        family="poisson",
    )
    net.fit(x, y, groups)
    rates = net.predict(x, groups)

Omit ``projection`` to keep the shared path equal to ``h``. The encoder must
return a matrix of shape (rows, inputs). The optional ``dim`` checks the
output width after projection. Use one-dimensional targets. Move the model
and data to the same device and floating-point dtype before fitting.

===========  ============  ==============================
kind         Contribution  Parameters per label
===========  ============  ==============================
intercept    b             outputs
slope        B h           outputs × inputs
affine       B h + b       outputs × (inputs + 1)
===========  ============  ==============================

``intercept`` is the default. Each call to ``fit`` resets individual effects
and reuses network weights. An unknown label contributes zero for that
factor alone. Omit the group mapping at prediction to omit all effects.
A nonlinear prediction with zero effects can differ from a marginal mean.
A state dict restores weights and label mappings in the same architecture.

For a custom PyTorch training loop, ``MixedLinear`` includes a shared linear
map and one factor. Codes start at zero. Use -1 for an unseen group. The
training loop controls the loss and any penalty on ``layer.coefficients``.

.. code-block:: python

    import torch
    from pygmem import MixedLinear

    layer = MixedLinear(8, 4, n_groups=2, kind="slope")
    features = torch.randn(3, 8)
    personalized = layer(features, torch.tensor([0, 1, -1]))
    population = layer(features)

Training and objectives
~~~~~~~~~~~~~~~~~~~~~~~

The neural estimator defaults to full-batch Adam. Joint updates use a
single forward pass per epoch. Alternating updates train the shared
parameters first, then recompute the loss with those updated weights
before training the individual coefficients. Each block gets ``epochs``
updates. Set ``block_size`` to the number of consecutive passes per block.

.. code-block:: python

    net.fit(
        x, y, groups, strategy="alternating", block_size=5,
        optimizer=torch.optim.SGD, lr=0.01, lr_effects=0.02,
    )

The optimizer factory must accept parameter groups and a learning rate
and support ``step()`` without a closure. The default ``lr_effects`` equals
``lr``. Running statistics in training-mode layers such as batch normalization
are updated on each forward pass. Set frozen modules to evaluation mode
before fitting.

``forward`` returns raw scores. ``predict`` returns the conditional response
mean. The three built-in objectives use the raw scores directly.

===========  ================  ===========================================
family       Mean given score  Loss per observation, up to constants
===========  ================  ===========================================
gaussian     score             Half squared error with unit variance
poisson      exp(score)        exp(score) − target × score
bernoulli    sigmoid(score)    Binary cross entropy with logits
===========  ================  ===========================================

Pass a custom criterion such as ``criterion=nn.L1Loss()`` to the constructor
to replace the data loss. It takes predictions on the response scale and
targets and returns a scalar **mean**. The family still controls the link
and target validation.

``net.loss(scores, y)`` multiplies the mean data loss by the row count,
then adds half the squared norm of each group's coefficients divided by
``scale**2``. The default scale is 1. This gives a fixed Gaussian penalty
for the likelihood objectives. Use ``scale=None`` for free coefficients.
With any penalized factor, the shared weights and biases also receive an
L2 penalty of ``0.5 * shared_l2 * sum(p**2)``, with ``shared_l2=0.01`` by
default. Otherwise the default is zero. This discourages shrinking the
effects while inflating the decoder weights. It cannot guarantee a unique
parameterization for arbitrary networks. Tune both strengths on validation
data. For the original unpenalized objective set all scales to ``None``
and ``shared_l2=0``. This point estimator remains the default.

Variational random effects (0.4 development)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``estimation="variational"`` to learn one diagonal Gaussian per label.
Here we fit a scalar offset on top of a known predictor and estimate both
the population and residual standard deviations.

.. code-block:: python

    import torch
    from torch import nn
    from pygmem import Gaussian, NeuralMixedModel, RandomEffect

    x = torch.zeros(6, 1)
    y = torch.tensor([0.9, 1.0, 1.1, -0.9, -1.0, -1.1])
    ids = {"rat": ["A"] * 3 + ["B"] * 3}
    model = NeuralMixedModel(
        encoder=nn.Identity(),
        effects=[RandomEffect("rat", scale="learned")],
        decoder=nn.Identity(),
        family=Gaussian(scale="learned"),
        estimation="variational",
    )
    model.fit(x, y, ids, epochs=500, lr=0.03)
    print(model.prior("rat").stddev, model.observation.scale)
    print(model.posterior("rat", "A").mean, model.posterior("rat", "A").stddev)

A numeric effect scale stays fixed (default 1). ``scale="learned"`` learns one
population standard deviation per factor. Use ``prior=NormalPrior(covariance="diagonal")``
instead for one per coefficient. Import ``NormalPrior``, ``Poisson`` and
``Bernoulli`` from ``pygmem``. The three family names still work. The Gaussian
noise scale defaults to 1. The posterior always has separate standard deviations
per label and coefficient. Both accessors return PyTorch Normal distributions
with the coefficient shape, including a final bias column for affine effects.

The objective sums expected negative log likelihood over rows and adds one
Gaussian KL divergence per label and factor. Gaussian observations with a
plain ``nn.Linear`` or ``nn.Identity`` decoder have an exact expectation for
any encoder. Other decoders and families use reparameterized draws shared by
all rows of each label (``fit(n_samples=1)`` by default). Alternating updates
put the prior and noise scales in the shared block and the posterior parameters
in the individual block. Optional network L2 defaults to zero in this mode.
Custom criteria, unpenalized effects and ``loss(scores, y)`` require point estimation.

``predict`` evaluates the network at posterior mean coefficients. It stays
deterministic and gives zero effects to unseen labels. Use ``predictive`` for
a mean on the response scale integrated over effects, including the population
law for each unseen label. Repeated rows of a label share one draw per sample.

.. code-block:: python

    future = torch.zeros(2, 1)
    groups = {"rat": ["A", "new"]}
    prediction = model.predictive(future, groups, n_samples=500)
    print(prediction.mean, prediction.effect_variance, prediction.noise_variance)
    lower, upper = prediction.interval(0.95)

``prediction.variance`` adds the variance of conditional means to the average
conditional observation variance. Intervals are pointwise for future responses,
conditional on the estimated shared parameters. The linear Gaussian case has
exact moments and quantiles under the fitted posterior. Other cases use
Monte Carlo moments and empirical quantiles of simulated responses.
Mean-field estimates can be overconfident when coefficients are correlated.

Gaussian panels
~~~~~~~~~~~~~~~

For Gaussian trajectories on a common time grid, ``GaussianPanel(q)`` provides
a separate, exact marginal loss. Pass residuals of shape (groups, times)
and a shared design of shape (times, q). Train the loss module's covariance
parameters alongside the mean network. Its ``forecast`` method conditions
on an observed prefix of each trajectory.

.. code-block:: python

    import torch
    from pygmem import GaussianPanel

    panel = GaussianPanel(q=1)
    z = torch.ones(3, 1)
    mean = torch.zeros(2, 3)
    observations = torch.tensor([[2.0, 3.0, 4.0], [1.0, 1.5, 2.0]])
    loss = panel(observations - mean, z)
    future = panel.forecast(mean, observations[:, :2], z)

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

See the `reproducible experiments <https://github.com/mcordier/pygmem/blob/master/notebooks/README.md>`_ for synthetic and longitudinal comparisons.

Migration from 0.2
------------------

The default GMEM strategy updates both blocks jointly in shuffled batches
of up to 100 observations. For the original order of updates, use
``strategy="alternating"``. By default this runs ``epochs`` shared passes
then ``epochs`` individual passes per ``max_iterations`` cycle. To switch
after each pass set ``block_size=1``. The two learning rates remain
``lr_f`` and ``lr_r``. All groups in a batch contribute gradients. The
original implementation manually injected gradients and could ignore
the supplied criterion. Exact training trajectories will differ.

GMEM accepts the same family names, or the legacy ``theta`` callback.
``torch.exp`` and ``torch.sigmoid`` select Poisson and Bernoulli losses.
Other callbacks default to half squared error on the response scale.
Use ``predict`` on a separate validation set. Validation arguments that
were previously ignored raise an error.

The neural GMEM now uses the supplied Z features. Equal-width X and Z
use the same encoder. For different widths Z goes directly to the
individual transformation. Pass the same columns for X and Z to reproduce
the original latent input. The shared layer emits one value per decoder
input. Complete checkpoints with a broadcast shared value are expanded
on load.

Old nonlinear checkpoints omitted encoder and decoder weights. They cannot
restore the learned function and must be retrained. Loading now reports
missing keys. New checkpoints include these layers.
