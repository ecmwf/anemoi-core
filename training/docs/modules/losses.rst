########
 Losses
########

This module is used to define the loss function used to train the model.

Anemoi-training exposes a couple of loss functions by default to be
used, all of which are subclassed from ``BaseLoss``. This class enables
scaler multiplication, and graph node weighting.

.. automodule:: anemoi.training.losses.base
   :members:
   :no-undoc-members:
   :show-inheritance:

******************************
 Deterministic Loss Functions
******************************

By default anemoi-training trains the model using a mean-squared-error,
which is defined in the ``MSELoss`` class in
``anemoi/training/losses/mse.py``. The loss function can be configured
in the config file at ``config.training.training_loss``, and
``config.training.validation_metrics``.

The following loss functions are available by default:

-  ``MSELoss``: mean-squared-error.
-  ``RMSELoss``: root mean-squared-error.
-  ``MAELoss``: mean-absolute-error.
-  ``HuberLoss``: Huber loss.
-  ``LogCoshLoss``: log-cosh loss.
-  ``BinaryCrossEntropyLoss``: binary cross-entropy with an optional focal
   term, for predicted probabilities (see below).
-  ``CrossEntropyLoss``: cross-entropy for a categorical variable, see
   :ref:`categorical-loss-functions`.
-  ``CombinedLoss``: Combined component weighted loss.

``MSELoss``, ``MAELoss``, ``HuberLoss`` and ``LogCoshLoss`` also apply
per-sample ``weights`` passed to them by the training method, such as the
noise-level weights of EDM diffusion. ``RMSELoss`` does not take them, so
EDM diffusion rejects it as its training loss.

All the above losses by default are averaged across the grid nodes,
ensemble dimension and batch size. Losses can also consider specific
weighting either spatial, vertical or specific to the variables used.
Those weights are defined via `scalers`. For example spatial scaling
based on the area of the nodes needs is done using the ``node_weights``
as a scaler. For more details on the loss function scaling please refer
to :ref:`loss-function-scaling`.

.. graphviz::
   :align: center
   :caption: How a configured loss gets its weights. Each dataset has its own scalers and its own loss.

   digraph lossbuild {
     rankdir=LR;
     node [width=1.7];

     scfg [label="training.scalers\n(per dataset)", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];
     lcfg [label="training.training_loss\n(per dataset)\n_target_, scalers: [...]", shape=note, style=filled, fillcolor="#fff8e1", color="#c9a227"];

     pool [label="available scalers\ngeneral_variable, pressure_level,\nnode_weights, time_steps, ..."];
     select [label="select scalers\nnames, '*' (all),\n'!name' (exclude)"];
     loss [label="loss object\n(e.g. MSELoss)\nweights = product of\nselected scalers", fillcolor="#fbe9e7", color="#c0504d"];
     wrap [label="optional wrappers\nCombinedLoss, Multiscale,\nTimeAggregate", fillcolor="#f4f4f4", color="#999999"];

     scfg -> pool [label="create_scalers()"];
     pool -> select;
     lcfg -> select;
     select -> loss [label="get_loss_function()"];
     wrap -> loss [style=dashed, label="wrap one or\nmore losses"];
   }

These are available in the ``anemoi.training.losses`` module and are
referenced by their flat path, ``anemoi.training.losses.{class_name}``
(for example ``anemoi.training.losses.MSELoss``). Config validation only
accepts this flat form for the losses listed above and the spectral
losses; the wrappers are referenced by their module path
(``anemoi.training.losses.combined.CombinedLoss``,
``anemoi.training.losses.aggregate.TimeAggregateLossWrapper``) or as
``anemoi.training.losses.MultiscaleLossWrapper``.

For example, to use the ``MSELoss`` class, you would
reference it in the config as follows:

.. code:: yaml

   # loss function for the model
   training_loss:
      datasets:
         your_dataset_name:
            # loss class to initialise
            _target_: anemoi.training.losses.MSELoss
            scalers: [pressure_level, general_variable, node_weights, time_steps]

*********************************
 Binary Cross-Entropy and Focal
*********************************

``BinaryCrossEntropyLoss`` is intended for rare 0/1 fields, such as a
mask. The prediction must be a **probability in [0, 1]**, not a logit,
for example the output of a sigmoid bounding on that variable. The
target must also be in [0, 1], so the variable must not be standardised.
The options are:

-  ``focal_gamma`` (default 0): focusing parameter of the focal loss. 0
   gives the plain binary cross-entropy; larger values down-weight points
   that are already predicted well.
-  ``alpha`` (default unset): weight ``alpha`` on positives and ``1 -
   alpha`` on negatives.
-  ``pos_weight`` (default 1): extra factor on the positive term.
-  ``eps`` (default 1e-6): the prediction is clamped to ``[eps, 1 -
   eps]``, so saturated predictions of exactly 0 or 1 give a finite loss.
   The clamp is straight-through: outside it the gradient is the one at
   the nearest bound, with the right sign, so confidently wrong points
   keep learning. Near saturation gradients reach about ``1 / eps``, which
   can overflow in float16, so train with bfloat16 or float32.
-  ``ensemble_mean`` (default false): with an ensemble, score the mean of
   the members' probabilities instead of each member on its own, see
   below.

The loss is computed in float32 with autocast disabled. Points where the
target is NaN are excluded from the loss and from its normalisation (the
result is the scaler-weighted mean over the valid points), whatever
``ignore_nans`` is; with ``ignore_nans: true`` points where the
prediction is NaN are excluded too.

With an ensemble, each member is scored on its own and the members' losses
are averaged, so as for ``CrossEntropyLoss`` (see
:ref:`categorical-loss-functions`), the loss does not reward spread between
members. With ``ensemble_mean: true`` it scores the mean of the members'
probabilities instead (the clamp and the focal term apply to the mean),
so that only the mean over the members is a calibrated probability, not
each member on its own. With a single member, both give the same loss.

.. warning::

   Only the plain loss (``focal_gamma: 0``, no ``alpha``, ``pos_weight:
   1``) is minimised by the calibrated probability. With ``focal_gamma``,
   ``alpha`` or ``pos_weight`` the trained output is a **score**, not a
   calibrated probability: it ranks points, a decision threshold has to
   be chosen on validation data, and it should not be read as a
   probability.

As the loss averages over the variables it covers, use it as a child of
``CombinedLoss`` with ``predicted_variables`` to apply it to one variable
only, next to other losses on the remaining variables:

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.combined.CombinedLoss
            losses:
               - _target_: anemoi.training.losses.MSELoss
                 predicted_variables: [2t, 10u, 10v]
                 scalers: [general_variable, node_weights]
               - _target_: anemoi.training.losses.BinaryCrossEntropyLoss
                 predicted_variables: [tc_mask]
                 focal_gamma: 2.0
                 alpha: 0.25
                 scalers: [general_variable, node_weights]
                 ignore_nans: true
            loss_weights: [1.0, 1.0]

The loss is computed in normalised space, and it checks the targets of
its first batch: it raises a ``ValueError`` if any valid target lies
outside [0, 1], as happens when the variable is normalised with
``mean-std``. Variables not listed in the normaliser config get its
``default`` method, often ``mean-std``. List the variable under ``none``
(or use ``min-max`` or ``max``) in
``data.datasets.<dataset>.processors.normalizer.config``:

.. code:: yaml

   data:
      datasets:
         your_dataset_name:
            processors:
               normalizer:
                  _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                  config:
                     default: "mean-std"
                     none:
                        - "tc_mask"

.. note::

   Only the first batch is checked, so the normaliser config remains
   your responsibility.

******************************
 Probabilistic Loss Functions
******************************

The following probabilistic loss functions are available by default:

-  ``CRPS``: Kernel CRPS loss for ensemble predictions. ``alpha=0`` gives
   standard CRPS, ``alpha=1`` gives fair CRPS, and values between 0 and 1
   give the almost fair CRPS formulation (`Lang et al. (2024)
   <http://arxiv.org/abs/2412.15832>`_). The default ``alpha: 0.95``
   combines 5% standard CRPS with 95% fair CRPS.
   The ``backend`` option can be set to:

   - ``naive``: simple loop over unordered ensemble-member pairs, avoiding
     materialization of the full pairwise tensor.
   - ``stable``: materializes pairwise tensors and uses the numerically
     stable all-pairs formulation.
-  ``EnergyScoreLoss``: Energy score with a configurable joint outcome.
   ``norm_over`` lists the dimensions that form one outcome, any non-empty
   combination of ``time``, ``grid`` and ``variables``. For example,
   ``[grid]`` gives one spatial score per variable and output step,
   ``[variables]`` one joint variable score per grid node and output step,
   ``[grid, variables]`` one score over the complete field at each output
   step, ``[time]`` one score over the output steps per grid node and
   variable, and ``[time, grid, variables]`` one score over all output steps
   of one model call. Rollout steps are separate model calls, scored one by
   one and then averaged, so ``time`` never spans them. Norms over ``time``
   need at least two output steps, so they cannot be used inside
   ``TimeAggregateLossWrapper`` and are left out of per-timestep validation
   metrics.
   Scalers on dimensions included in ``norm_over`` define the weighted norm
   ``sqrt(sum(weight * difference**2))``. Other scalers multiply the completed
   score directly, so the same scaler can have a different effective strength
   when ``norm_over`` changes. When ``grid`` is not in the norm, node weights
   are applied after the norm and should normally sum to one, as for
   pointwise losses. When ``time`` is in the norm, output-step weights act
   inside it. With step weights that sum to one, an error that is the same
   at every step gives the same score as scoring each step separately and
   averaging.

The config for these loss functions is the same as for the
deterministic:

.. code:: yaml

   # loss function for the model
   training_loss:
      datasets:
         your_dataset_name:
            # loss class to initialise
            _target_: anemoi.training.losses.CRPS
            alpha: 0.95
            scalers: [pressure_level, general_variable, node_weights, time_steps]

The ensemble examples below use the standard global ensemble scaler set. Adapt
the list when the selected training scaler configuration defines different
scalers.

.. _categorical-loss-functions:

****************************
 Categorical Loss Functions
****************************

``CrossEntropyLoss`` is a cross-entropy loss for a categorical
variable, such as precipitation type. The categorical variable is stored
in the dataset as one variable per class, and the loss sees exactly these
class variables:

-  the predictions are class probabilities, one per class (and per member,
   for an ensemble), from a ``SoftmaxBounding`` on the class variables
   (see below);
-  the targets are a one-hot or soft (fractional) class distribution, so
   the class variables must not be normalised;
-  the class order is the order of the class variables in the dataset.

Select the class variables with ``predicted_variables``, normally as one
child of a ``CombinedLoss`` next to the loss for the other variables, as in
the example at the end of this section.

The model itself turns its outputs for the class variables into
probabilities with a ``SoftmaxBounding`` in the model config, so a trained
model outputs probabilities at inference too. The bounding lists the
classes of one categorical variable; a model with several categorical
variables needs one bounding for each:

.. code:: yaml

   model:
     bounding:
       datasets:
         your_dataset_name:
           # precipitation type
           - _target_: anemoi.models.layers.bounding.SoftmaxBounding
             variables: [ptype_rain, ptype_snow, ptype_sleet]
           # a second categorical variable gets its own bounding
           - _target_: anemoi.models.layers.bounding.SoftmaxBounding
             variables: [flash_count_0, flash_count_1_10, flash_count_gt10]

On its first call, the loss checks that the predictions are non-negative
and sum to one over the classes, and raises an error otherwise, for example
when the bounding is missing. As in ``BinaryCrossEntropyLoss``, the
probabilities are clamped to at least ``eps`` (default ``1e-6``) inside the
logarithm, with a straight-through gradient.

For a single 0/1 field whose prediction is already a probability, for
example from a sigmoid bounding, see ``BinaryCrossEntropyLoss`` above.

For a single prediction the loss is the usual cross-entropy,
``-sum_c q(c) log p(c)``, where ``q`` is the target distribution and ``p``
the predicted probabilities. For an ensemble of M members, each member is
scored on its own and the losses are averaged:
``-(1/M) sum_m sum_c q(c) log p_m(c)``.
A member's loss does not depend on the other members, so the loss does not
reward the members for having spread: every member is trained towards the
same calibrated class probabilities. The members' probabilities can still
differ where their predicted weather differs, but the loss itself creates
no spread. Each member's output is a usable probability on its own, and
the forecast probability is the mean of the members' probabilities.

With ``ensemble_mean: true`` the loss scores the mean of the members'
probabilities instead, ``-sum_c q(c) log((1/M) sum_m p_m(c))``. This scores the
ensemble as a whole: members can disagree at less cost as long as their mean
is right, but the loss still has no term that rewards spread. Only the mean
over the members is then a calibrated probability, not each member on its
own, so running with a different number of members than in training can
change the forecast probabilities. With a single member, both give the same
loss.

.. code:: yaml

   - _target_: anemoi.training.losses.CrossEntropyLoss
     scalers: [node_weights]
     predicted_variables: [ptype_rain, ptype_snow, ptype_sleet]
     ensemble_mean: true

With ``ignore_nans: true`` a grid point where any class of the target, or of
the prediction (of any member), is NaN does not contribute to the loss.

The loss returns one term ``-q(c) log p(c)`` per class, so scalers on the
variable dimension and the usual reduction apply. With the default
``squash_mode="avg"`` the class terms are averaged, so the reported loss is
the cross-entropy divided by the number of classes ``C``.

Optional per-class weights are set with a variable scaler such as
``general_variable``. For a one-hot target this multiplies the cross-entropy
at each grid point by the weight of the observed class. Classes with larger
weights then get higher probabilities than their observed frequency, so the
probabilities are no longer calibrated. The weights are set per class
variable in the scaler config, and the loss must list the scaler:

.. code:: yaml

   scalers:
     datasets:
       your_dataset_name:
         general_variable:
           _target_: anemoi.training.losses.scalers.GeneralVariableLossScaler
           weights:
             default: 1
             ptype_rain: 0.4
             ptype_snow: 0.8
             ptype_sleet: 2.0

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.CrossEntropyLoss
         predicted_variables: [ptype_rain, ptype_snow, ptype_sleet]
         scalers: [general_variable, node_weights]

The example below trains the continuous variables with CRPS and the
precipitation type classes with the cross-entropy:

.. code:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.combined.CombinedLoss
         scalers: [node_weights, time_steps]
         loss_weights: [1.0, 1.0]
         losses:
           - _target_: anemoi.training.losses.CRPS
             predicted_variables: [2t, msl, 10u, 10v]
           - _target_: anemoi.training.losses.CrossEntropyLoss
             predicted_variables: [ptype_rain, ptype_snow, ptype_sleet]

************************
 Combined Loss Functions
************************

``CombinedLoss`` evaluates multiple child losses and applies the corresponding
``loss_weights`` before adding their results. For example:

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.combined.CombinedLoss
         scalers: [pressure_level, general_variable, node_weights, time_steps]
         loss_weights: [1.0, 0.1]
         losses:
           - _target_: anemoi.training.losses.CRPS
             alpha: 0.95
           - _target_: anemoi.training.losses.EnergyScoreLoss
             fair: true
             norm_over: [grid]

********************************
 Selecting and Pairing Variables
********************************

``LossVariableMapper`` pairs each predicted variable with the reference
variable used to compute the loss.

In the forward pass, the model outputs a set of variables, referred to as
``predicted_variables``. By default, each predicted variable is compared
against a reference of the same name. For example, if the training data
contains a total precipitation variable (``tp``) defined as diagnostic, the
model outputs a ``tp`` prediction and the loss is computed against the
reference ``tp`` data.

You only need to set ``predicted_variables`` and ``target_variables`` when the
loss reference differs from the predicted variable name. A single predicted
variable can also be paired with multiple targets. The example below adds an
extra loss term that computes the ``MAELoss`` on ``tp`` against ``imerg``, a
global precipitation product:

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.MAELoss
         scalers: [node_weights]
         predicted_variables: [tp]
         target_variables: [imerg]

The two lists define pairs in the same order and must have equal length. Omit
``target_variables`` to reuse the ``predicted_variables`` names. The wrapper
also filters variable-dependent scalers to the selected predictions.

For a ``CombinedLoss``, configure the variables on the child loss to which the
selection applies. For a ``MultiscaleLossWrapper``, configure them on its
``per_scale_loss``, and for a ``TimeAggregateLossWrapper`` on its ``loss_fn``.
The variable selection is then applied around the whole wrapper, so the
wrapper only smooths or aggregates the selected variables. Pairing differently
named variables also enables the compatibility checks described in
:ref:`variable-compatibility-checks`.

******************************
 Time Aggregate Loss Functions
******************************

These loss functions encourage the model to produce **temporally consistent** outputs
i.e. output sequences that are internally coherent over
time.

:class:`~anemoi.training.losses.aggregate.TimeAggregateLossWrapper`
applies a base loss function to *time-aggregated*
versions of the prediction and target. The
following aggregations are supported:

.. list-table::
   :widths: 15 85
   :header-rows: 1

   -  -  Aggregation
      -  Description

   -  -  ``mean``
      -  Mean over the output time window — penalises bias in the
         temporal average.

   -  -  ``max``
      -  Maximum over the output time window — penalises errors in peak
         values.

   -  -  ``min``
      -  Minimum over the output time window — penalises errors in
         minimum values.

   -  -  ``diff``
      -  Consecutive step-to-step differences
         (``pred[:, 1:] - pred[:, :-1]``) — penalises unrealistic
         temporal transitions and discontinuities.

The wrapper accumulates the specified loss function evaluated on each aggregation in
turn and returns the average. The ``time_steps`` scaler is
intentionally excluded from the inner ``loss_fn`` (temporal aggregation
collapses the time dimension) and only spatial and variable scalers should
be listed there.

.. note::

   ``TimeAggregateLossWrapper`` requires an output time dimension
   greater than one, as it is not
   meaningful for single-step tasks.

The aggregations are selected with ``time_aggregation_types`` and the
wrapped loss with ``loss_fn``. The wrapper's ``scalers`` are passed on to
``loss_fn``. A typical setup combines it with the per-step loss:

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.combined.CombinedLoss
            loss_weights: [0.6, 0.4]
            losses:
               - _target_: anemoi.training.losses.MSELoss
                 scalers: [pressure_level, general_variable, node_weights, time_steps]
               - _target_: anemoi.training.losses.aggregate.TimeAggregateLossWrapper
                 scalers: [pressure_level, general_variable, node_weights]
                 time_aggregation_types: [mean, max, min, diff]
                 loss_fn:
                    _target_: anemoi.training.losses.MSELoss

The time aggregate loss is very useful when training any
temporal downscaler. The pre-built config variants ``single_MSE_aggregation``
and ``ensemble_multiscale_aggregation`` combine it with the primary loss inside a
:class:`~anemoi.training.losses.combined.CombinedLoss`.

.. _multiscale-loss-functions:

***************************
 Multiscale Loss Functions
***************************

The ``MultiscaleLossWrapper`` implements the multiscale loss formulation
introduced in <https://arxiv.org/abs/2506.10868>. It wraps any base loss
(for example, ``CRPS`` or ``EnergyScoreLoss``) and evaluates it at multiple
spatial scales by progressively smoothing both predictions and targets. Each
scale loss is computed on the *residual* between successive smoothing levels,
so coarser scales capture large-scale errors and finer scales capture
small-scale structure.

The number of weights must equal the number of smoothing levels. A final
``null`` entry in ``loss_matrices`` (or the implicit full-resolution
scale appended when using on-the-fly generation) represents the
unsmoothed field. The examples use equal weights so that no scale is preferred;
these can be tuned for a specific application.

All smoothing configuration is provided through the single
``multiscale_config`` key, which supports two modes:

On-the-fly mode (builds smoothing matrices from the graph at runtime):

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.MultiscaleLossWrapper
            weights: [1.0, 1.0, 1.0, 1.0]   # num_scales + 1 entries
            multiscale_config:
               num_scales: 3                   # 3 smoothed + 1 full-res appended automatically
               base_num_nearest_neighbours: 4
               base_sigma: 0.1
               scale_factor: 2                 # neighbours and sigma double each level
            per_scale_loss:
               _target_: anemoi.training.losses.CRPS
               scalers: [pressure_level, general_variable, node_weights, time_steps]
               ignore_nans: False
               no_autocast: True
               alpha: 0.95

For direct control over each graph-based smoother, replace the compact
geometric-progression settings with an explicit ``smoothers`` mapping. For an
N320 grid, the following values provide a possible starting point and should be
refined for the forecast grid and application:

.. code:: yaml

   multiscale_config:
      # Define smoothers from finest to coarsest. The wrapper evaluates them
      # in reverse order and appends the unsmoothed field as the final scale.
      smoothers:
         smooth_25km:
            num_nearest_neighbours: 128
            sigma: 0.0039
         smooth_50km:
            num_nearest_neighbours: 128
            sigma: 0.0078
         smooth_100km:
            num_nearest_neighbours: 128
            sigma: 0.0157

Here, ``sigma`` is an angular distance: ``sigma * 6371 km``. It gives the
approximate physical scale.

.. figure:: ../images/multiscale-knn-smoothers.png
   :alt: Normalized weights for the 25, 50, and 100 kilometre 128-nearest-neighbour smoothers
   :align: center
   :width: 100%

   Normalized weights for the 128-nearest-neighbour smoothers.

The multiscale loss applies its inner score to the residual between consecutive
smoothing levels, followed by the residual between the original field and the
finest smoothing level:

.. figure:: ../images/multiscale-scale-decomposition.png
   :alt: Example field decomposed into coarsest, intermediate, fine, and finest spatial scales
   :align: center
   :width: 90%

   Example decomposition into the coarsest field, two differences between
   smoothing levels, and the finest residual.

File-based mode (load precomputed ``.npz`` matrices from disk):

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.MultiscaleLossWrapper
            weights: [1.0, 1.0, 1.0, 1.0]   # must match number of loss_matrices entries
            multiscale_config:
               loss_matrices_path: /path/to/truncation-matrices
               loss_matrices:
                  - filter_O96_w=gaussian_d=8.0x.npz   # coarsest scale
                  - filter_O96_w=gaussian_d=4.0x.npz
                  - filter_O96_w=gaussian_d=2.0x.npz
                  - null                                # full resolution (no smoothing)
            per_scale_loss:
               _target_: anemoi.training.losses.CRPS
               scalers: [pressure_level, general_variable, node_weights, time_steps]
               ignore_nans: False
               no_autocast: True
               alpha: 1.0

.. note::

   The top-level ``loss_matrices_path`` and ``loss_matrices`` kwargs are
   still accepted for backward compatibility but are deprecated. Move
   them inside ``multiscale_config``.

****************************
 Graph Score Loss Functions
****************************

Graph scores evaluate ensemble forecasts over spatial neighbourhoods. Unlike
pointwise scores, they can measure whether forecasts reproduce spatial
structure across nearby nodes or along the edges connecting them. The available
losses include a neighbourhood energy score, energy and CRPS scores over edge
differences, and a graph variogram score. For their definitions, see
https://arxiv.org/html/2607.19161v1.

Neighbour graph for graph scores
================================

Graph scores use edges from the model graph; they do not construct a separate
graph. Add a ``data``-to-``data`` edge set to the graph configuration alongside
the edges used by the model. For example:

.. code-block:: yaml

   graph:
     edges:
       # Keep the encoder, processor, and decoder edges used by the model.

       - source_name: data
         target_name: data
         edge_builders:
           - _target_: anemoi.graphs.edges.KNNEdges
             num_nearest_neighbours: 9
         attributes: {}

KNN includes the data point itself. Retaining that edge gives a closed
neighbourhood which contains the point and its eight nearest non-self neighbours.
The number of neighbours can be adjusted for the forecast grid.

The empty edge-attribute mapping retains a raw weight of 1 for every edge. Use
``row_normalize: true`` in the loss graph so that the neighbourhood weights at
each destination node sum to 1:

.. code-block:: yaml

   loss_graph:
     edges_name: [data, to, data]
     row_normalize: true

Row normalization is performed independently for each destination node. With
``ignore_nans: true``, the weights are re-normalized over the valid neighbours
for each score evaluation. ``node_weights`` are used as
quadrature weights and are configured through ``scalers`` on the loss.

``GraphEnergyScoreLoss``, ``GraphEdgeEnergyScoreLoss``, and
``GraphVariogramScoreLoss`` use ``fair: true`` for the fair finite-ensemble
estimator and ``fair: false`` for the standard empirical estimator.
``GraphEdgeCRPSLoss`` expresses the same choice through ``alpha``: 1 gives fair
CRPS, 0 gives standard CRPS, and intermediate values give almost-fair CRPS.

Example: graph energy with a global spatial anchor
==================================================

This combines neighbourhood structure from the graph energy score with a
low weight energy score anchor over the complete spatial field for each variable:

.. code-block:: yaml

   training:
     training_loss:
       datasets:
         data:
           _target_: anemoi.training.losses.combined.CombinedLoss
           loss_weights: [1.0, 0.1]
           losses:
             - _target_: anemoi.training.losses.GraphEnergyScoreLoss
               fair: true
               scalers: [pressure_level, general_variable, node_weights, time_steps]
               loss_graph:
                 edges_name: [data, to, data]
                 row_normalize: true
             - _target_: anemoi.training.losses.EnergyScoreLoss
               fair: true
               norm_over: [grid]
               scalers: [pressure_level, general_variable, node_weights, time_steps]

Edge scores
===========

``GraphEdgeCRPSLoss``, ``GraphEdgeEnergyScoreLoss``, and
``GraphVariogramScoreLoss`` use an open neighbourhood. They remove self-edges
once when the loss graph is constructed, before row normalization, so the
self-containing graph above can be reused. For example:

.. code-block:: yaml

   training:
     training_loss:
       datasets:
         data:
           _target_: anemoi.training.losses.GraphEdgeEnergyScoreLoss
           fair: true
           scalers: [pressure_level, general_variable, node_weights, time_steps]
           loss_graph:
             edges_name: [data, to, data]
             row_normalize: true

Use ``GraphEdgeCRPSLoss`` with ``alpha`` or ``GraphVariogramScoreLoss`` with
``p`` to select the other edge statistics.

Graph Laplacian smoothness
==========================

``GraphLaplacianSmoothnessLoss`` penalises roughness of the prediction on the
``data``-to-``data`` loss graph of the graph scores, set up as in `Neighbour
graph for graph scores`_. At each node ``i`` it forms the graph Laplacian

.. code-block:: text

   lap_i = sum_j w_ij * (f_i - f_j)

over the edges arriving at ``i``, squares it, and averages over the ensemble
members. With ``row_normalize: true`` the weights at each node sum to 1, so
``lap_i`` is the difference between the value at the node and the weighted
mean of its neighbours. Like the edge scores, it removes self-edges before row
normalization.

The penalty reads only the prediction: the target, and its missing values, do
not enter it. With ``ignore_nans: true``, missing prediction values are left
out of each neighbourhood, the weights are re-normalized over the neighbours
that are present, and nodes whose own value is missing do not count. It accepts deterministic and ensemble forecasts, and it works on
grid-sharded models the same way as the graph scores. Since the Laplacian of a
feature of size ``L`` on a grid of spacing ``h`` scales like ``(h / L)^2``, the
penalty falls mostly on grid-scale noise, but it also damps sharp real features
such as fronts. It is usually added with a small weight next to a pointwise loss:

.. code-block:: yaml

   training:
     training_loss:
       datasets:
         data:
           _target_: anemoi.training.losses.combined.CombinedLoss
           loss_weights: [1.0, 0.05]
           losses:
             - _target_: anemoi.training.losses.MSELoss
               scalers: [pressure_level, general_variable, node_weights]
             - _target_: anemoi.training.losses.GraphLaplacianSmoothnessLoss
               scalers: [node_weights]
               predicted_variables: [z_500, t_850]
               target_variables: [z_500, t_850]
               loss_graph:
                 edges_name: [data, to, data]
                 row_normalize: true

The penalty depends on the grid spacing, so the same weight smooths
differently at different resolutions.

Example: energy score at multiple scales
========================================

Any ensemble score supported as ``per_scale_loss`` can be used within
``MultiscaleLossWrapper``:

.. code-block:: yaml

   training:
     training_loss:
       datasets:
         data:
           _target_: anemoi.training.losses.MultiscaleLossWrapper
           weights: [1.0, 1.0, 1.0, 1.0]
           multiscale_config:
             num_scales: 3
             base_num_nearest_neighbours: 4
             base_sigma: 0.1
             scale_factor: 2
           per_scale_loss:
             _target_: anemoi.training.losses.EnergyScoreLoss
             fair: true
             norm_over: [grid, variables]
             scalers: [pressure_level, general_variable, node_weights, time_steps]

Example: multiscale CRPS with an edge CRPS for one variable
===========================================================

Variable selection belongs to the inner score. In this example, the first
term evaluates CRPS for all output variables, while the second evaluates edge
CRPS only for ``tp``:

.. code-block:: yaml

   training:
     training_loss:
       datasets:
         data:
           _target_: anemoi.training.losses.combined.CombinedLoss
           loss_weights: [1.0, 0.1]
           losses:
             - _target_: anemoi.training.losses.MultiscaleLossWrapper
               weights: [1.0, 1.0, 1.0, 1.0]
               multiscale_config:
                 num_scales: 3
                 base_num_nearest_neighbours: 4
                 base_sigma: 0.1
                 scale_factor: 2
               per_scale_loss:
                 _target_: anemoi.training.losses.CRPS
                 alpha: 0.95
                 scalers: [pressure_level, general_variable, node_weights, time_steps]
             - _target_: anemoi.training.losses.MultiscaleLossWrapper
               weights: [1.0, 1.0, 1.0, 1.0]
               multiscale_config:
                 num_scales: 3
                 base_num_nearest_neighbours: 4
                 base_sigma: 0.1
                 scale_factor: 2
               per_scale_loss:
                 _target_: anemoi.training.losses.GraphEdgeCRPSLoss
                 alpha: 1.0
                 scalers: [pressure_level, general_variable, node_weights, time_steps]
                 predicted_variables: [tp]
                 target_variables: [tp]
                 loss_graph:
                   edges_name: [data, to, data]
                   row_normalize: true

.. _compiling-graph-scores:

Compiling graph scores
======================

Graph scores can be selected through ``model.compile``:

.. code-block:: yaml

   model:
     compile:
       - module: anemoi.training.losses.GraphEnergyScoreLoss
         options:
           dynamic: false
       - module: anemoi.training.losses.GraphVariogramScoreLoss
         options:
           dynamic: false
       - module: anemoi.training.losses.GraphEdgeCRPSLoss
         options:
           dynamic: false
       - module: anemoi.training.losses.GraphEdgeEnergyScoreLoss
         options:
           dynamic: false
       - module: anemoi.training.losses.GraphLaplacianSmoothnessLoss
         options:
           dynamic: false

Only classes present in the configured loss need to be listed.

************************
Spectral loss functions
************************

Some loss functions operate in spectral space rather than directly in grid-point space.
This is useful when the error characteristics are better expressed by scale (wavenumber)
than by location, or when the loss should emphasise/regularise specific ranges of scales.

In Anemoi, spectral losses follow the same API as other losses (scalers/node weights, reduction,
etc.), but they additionally require a *spectral transform* configuration.

Spectral transforms
===================


Spectral losses rely on a transform that maps grid-point fields to spectral coefficients.

Supported transforms include:

* ``FFT2D``: 2D FFT for regular latitude/longitude grids (or any regular 2D field) with
  known ``x_dim`` and ``y_dim``.
* ``DCT2D``: 2D Discrete Cosine Transform for regular 2D fields. This transform requires
  the optional dependency ``torch-dct``.
* ``RegularSHT``: SHT on full longitude rings with Gaussian or equally spaced latitudes including both poles.
  Select ``regular_sht`` and specify ``nlat``, optional ``nlon`` (defaults to ``2 * nlat``),
  and ``latitude_grid`` (``legendre-gauss`` by default, or ``equiangular-poles``).
* ``ReducedSHT``: Spherical harmonic transform (SHT) on ECMWF's traditional reduced Gaussian grid. This can handle the
  native grid of ERA5 such as N320.
* ``OctahedralSHT``: Spherical harmonic transform (SHT) on the octahedral reduced Gaussian grid.

For a global 1-degree grid (360 longitudes by 181 latitudes, retrieved via MARS), use:

.. code-block:: yaml

   transform: regular_sht
   nlat: 181
   nlon: 360
   latitude_grid: equiangular-poles
   truncation: 90

Here ``equiangular-poles`` includes both poles, ordered north to south:
90, 89, ..., -89, -90 degrees for 181 rows. Longitudes increase eastward from
0 degrees in steps of ``360 / nlon``, with no duplicate 360-degree column.
Flatten with longitude varying fastest. The equally spaced latitude transform
uses `Clenshaw-Curtis quadrature <https://dlmf.nist.gov/3.5.iv>`_. To resolve
all retained spherical harmonics, it requires ``2 * truncation < nlat`` and
``2 * truncation < nlon``. Forward/inverse roundtrips recover fields restricted
to those harmonics; higher frequencies are removed by truncation.

``RegularSHT`` and ``InverseRegularSHT`` accept the same ``nlat``, ``nlon``,
``latitude_grid`` and ``truncation`` arguments. The inverse consumes coefficients
with shape ``[..., l, m]`` and returns ``[..., grid_points]``; move the variable
axis ahead of ``l, m`` when passing the forward wrapper's output to the inverse.

.. note::

   Forward SHT wrappers expect flattened grid points:
   ``[batch, time, ensemble, grid_points, variables]`` and return spectral coefficients with
   shape ``[batch, time, ensemble, l, m, variables]`` where ``l = truncation + 1``.

.. note::

   ``ReducedSHT`` and ``OctahedralSHT`` both perform a spherical harmonic transform on a reduced Gaussian grid.
   By default, longitude rings of equal length are transformed together using batched PyTorch FFTs
   and explicit backward formulas. Optional CUDA graphs can be enabled by setting
   ``use_graphed_rfft=True`` in the section of the config file corresponding to your spectral loss. This can provide
   significant speedups, but may not be supported on all devices and can have higher memory usage.

.. note::

   Before the transform is applied the grid can be subset to a subgrid by setting the optional ``subgrid`` argument.
   This can be a slice represented by a tuple, e.g. ``(0, 100)``, to select the first 100 gridpoints, or the string ``output_mask``
   that will restrict the grid to the region specified by the ``output_mask`` of LAM models.

   ``subgrid`` is only supported for the Cartesian transforms (``FFT2D`` / ``DCT2D``). Spherical harmonic
   transforms (``RegularSHT`` / ``ReducedSHT`` / ``OctahedralSHT``) compute the spectra over the whole domain and reject an
   explicit ``subgrid``.

   For example, to restrict an ``FFT2D`` loss to the first 100 gridpoints (a tuple) or to the LAM output
   region (``output_mask``):

   .. code-block:: yaml

      training_loss:
        datasets:
          your_dataset_name:
            _target_: anemoi.training.losses.LogSpectralDistance
            scalers: [general_variable]
            transform: fft2d
            x_dim: 10
            y_dim: 10
            subgrid: [0, 100]   # or, for a LAM model:  subgrid: output_mask


.. _spectral-projections:

Spectral projections
--------------------

Before the spectral transform is applied, but after the grid has been subset, an optional sparse projection can remap
the input field from its native (possibly unstructured) grid to the regular 2D grid
expected by the transform. This is configured via the ``projection_config`` key and
works with *any* spectral loss class (``SpectralCRPSLoss``,
``LogSpectralDistance``, ``FourierCorrelationLoss``, …). The same projection
options are supported by ``DTCWT2DLoss``; see its section below for rectangular
target-grid requirements.

Two modes are available:

- **From file** (``matrix_path``): load a precomputed sparse projection matrix from
  an ``.npz`` file. This is the most efficient option when the same projection is
  reused across many training runs.
- **From graph**: derive the projection at training startup from the model graph.
  The target grid can come from an existing edge set (``edges_name``) or be built
  from scratch using any ``anemoi.graphs`` node builder (``node_builder`` +
  ``num_nearest_neighbours`` + ``sigma``).

Example: spectral CRPS with a precomputed projection matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The typical setup for a limited-area model whose native grid is unstructured: the
projection matrix (generated offline) maps grid points to the ``[y_dim, x_dim]``
regular array expected by FFT2D.

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.SpectralCRPSLoss
         scalers: [general_variable]
         transform: fft2d
         x_dim: 256
         y_dim: 128
         projection_config:
           matrix_path: /path/to/projection.npz
         # subgrid: [0, 32768] # stretched-grid case, need to select y*x points first

Example: spectral L2 loss with a graph-derived projection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The projection can also be built at training startup directly from the model graph.
Use ``edges_name`` to reuse an existing edge set, or ``node_builder`` to define the
target grid from scratch (here a regular lat/lon grid) and let Anemoi compute
Gaussian-weighted nearest-neighbour weights.

.. code-block:: yaml

   # Option A: reuse an existing graph edge set
   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.LogSpectralDistance  # any spectral loss
         scalers: [general_variable]
         transform: fft2d
         x_dim: 256
         y_dim: 128
         projection_config:
           edges_name: [data, to, target_grid]  # [source nodes, relation, target nodes]

.. code-block:: yaml

   # Option B: build the target grid on the fly with a node builder
   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.LogSpectralDistance  # any spectral loss
         scalers: [general_variable]
         transform: fft2d
         x_dim: 256
         y_dim: 128
         projection_config:
           node_builder:
             _target_: anemoi.graphs.nodes.LatLonNodes
             # latitudes/longitudes define the regular target grid, e.g.:
             #   import numpy as np
             #   lats = np.repeat(np.linspace(90, -90, y_dim), x_dim)
             #   lons = np.tile(np.linspace(0, 360, x_dim, endpoint=False), y_dim)
             latitudes: [...]   # y_dim * x_dim values
             longitudes: [...]  # y_dim * x_dim values
             name: projection_target
           num_nearest_neighbours: 4
           sigma: 0.5
           row_normalize: false

Spectral kernel CRPS
====================

``SpectralCRPSLoss`` computes a CRPS-style probabilistic loss in spectral space.
Conceptually, it applies a spectral transform to both forecast ensemble and target,
then evaluates a kernel-CRPS over the resulting spectral representation (typically
interpreted as scale-dependent coefficients).

By default, complex coefficients are compared directly. Set
``coefficient_magnitude: true`` to compare their moduli instead, so that the
score depends on coefficient amplitude but not phase.

This loss is intended for *ensemble* training (``ensemble > 1``). For deterministic
training, consider spectral distance losses instead.

Example configuration (FFT2D)
-----------------------------

Use this for limited-area or other regular 2D fields that can be reshaped to
``[y_dim, x_dim]``:

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.SpectralCRPSLoss
         scalers: [general_variable]
         # Transform selection / geometry
         transform: fft2d
         x_dim: 256
         y_dim: 128
         coefficient_magnitude: true

Example configuration (reduced Gaussian grid SHT)
-------------------------------------------------

Use this for global models on the reduced Gaussian grid (only N320 supported):

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.SpectralCRPSLoss
         scalers: [general_variable]
         transform: reduced_sht
         grid: n320

Truncation is by default set to 319 for n320 grids, but can be set to a higher or lower value in the config file.
This truncation parameter defines how many wave numbers are included in the spectral representation.

.. _spectral-amse:

Spectral AMSE
=============

``SpectralAMSELoss`` implements the Adjusted Mean Squared Error of Subich et al.
(arXiv:2501.19374), which penalises per-wavenumber amplitude and phase-coherence
errors. It works with every spectral transform: for the SHT family the wavenumber
``L`` is the spherical-harmonic degree, while for ``fft2d`` and ``dct2d`` the
``(ky, kx)`` plane is binned into radial wavenumber bands
``L = round(sqrt(ky**2 + kx**2))``. This makes it usable on regular and
limited-area grids; note that patch-wise ``fft2d`` (``patch_size`` set) is not
supported.

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.SpectralAMSELoss
         scalers: [general_variable]
         transform: fft2d
         x_dim: 256
         y_dim: 128

With ``fft2d`` and ``dct2d`` the loss has one entry per radial band, so the
:class:`~anemoi.training.losses.scalers.SpectralDimensionScaler` (see
:ref:`spectral-loss-scalers`) must be sized to the number of bands:

- ``fft2d``: ``round(sqrt((y_dim // 2)**2 + (x_dim // 2)**2)) + 1``
  (144 for the example above)
- ``dct2d``: ``round(sqrt((y_dim - 1)**2 + (x_dim - 1)**2)) + 1``
  (286 for the example above)

Power Spectrum Loss
===================

``PowerSpectrumLoss`` (PSL) is a spectral loss that compares
the *power spectrum* (energy per total wavenumber) of the prediction against
that of the target, rather than comparing complex spectral coefficients
directly. This emphasises that the model reproduces the correct distribution
of variance across spatial scales.

Given spectral coefficients :math:`\hat{F}_{lm}` (prediction) and
:math:`F_{lm}` (target), with total wavenumber :math:`l` and zonal
wavenumber :math:`m`, the loss is

.. math::

   \mathcal{L} = \sum_l \Bigl( \sum_{m=-l}^{l} |\hat{F}_{lm}|^2
                              - \sum_{m=-l}^{l} |F_{lm}|^2 \Bigr)^{2}.

The spherical harmonic transforms only store :math:`m \ge 0`. For a real
field :math:`|F_{l,-m}| = |F_{lm}|`, so terms with :math:`m > 0` are counted
twice.

The chosen spectral transform must provide a ``power_spectral_density``
method: the SHT-based transforms (``regular_sht``, ``reduced_sht``,
``octahedral_sht``), where :math:`l` is the total wavenumber and :math:`m`
the zonal wavenumber, and the 2D Cartesian transforms (``fft2d``, ``dct2d``),
whose ``(ky, kx)`` plane is binned into radial wavenumber bands
:math:`l = \mathrm{round}(\sqrt{k_y^2 + k_x^2})`. Patch-wise ``fft2d``
(``patch_size`` set) is not supported.

.. note::

   Because the loss operates on power per wavenumber, any scaler registered
   on the grid dimension must be a
   :class:`~anemoi.training.losses.scalers.SpectralDimensionScaler` (sized to
   the spectral dimension), not a spatial weight such as ``node_weights``.
   For the SHT family the spectral dimension is ``truncation + 1``; for
   ``fft2d`` and ``dct2d`` it is the number of radial bands, see the formulas
   under :ref:`spectral-amse`.

Example configuration (octahedral SHT)
--------------------------------------

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.PowerSpectrumLoss
         transform: octahedral_sht
         truncation: 191
         nlat: 192
         scalers: ['pressure_level', 'general_variable', 'spectral_dim_mean']

Since a power-spectrum-only loss does not constrain the *phase* of the
field, ``PowerSpectrumLoss`` is most useful when combined with a
grid-point loss (e.g. ``MSELoss``) via ``CombinedLoss``, where it acts as
a spectral regulariser that discourages spectral blurring.

Combining spectral and grid-point losses
========================================

Spectral losses can be combined with standard grid-point losses through
``CombinedLoss``:

.. code-block:: yaml

   training_loss:
     datasets:
       your_dataset_name:
         _target_: anemoi.training.losses.combined.CombinedLoss
         losses:
           - _target_: anemoi.training.losses.MSELoss
             scalers: [general_variable, node_weights]
           - _target_: anemoi.training.losses.SpectralCRPSLoss
             scalers: [general_variable]
             transform: fft2d
             x_dim: 256
             y_dim: 128
         loss_weights: [1.0, 0.1]


*******************************
2D DTCWT loss
*******************************

``DTCWT2DLoss`` compares fields using a two-dimensional dual-tree complex
wavelet transform (DTCWT). It adds a band-summed score over six oriented
high-pass subbands at each level to MSE of the real low-pass residual. Unlike
spectral losses, the coefficients retain spatial information and form a pyramid of
different-sized grids.

Install the supported ``pytorch_wavelets`` backend with
``pip install 'anemoi-training[wavelet]'``. It is imported only when a wavelet
transform is constructed. The extra includes ``setuptools<81`` because
``pytorch-wavelets`` still imports the legacy ``pkg_resources`` API. A custom
Triton implementation of the DTCWT is planned but is not yet supported within Anemoi.

Example configuration:

.. code-block:: yaml

   _target_: anemoi.training.losses.DTCWT2DLoss
   grid_shape: [808, 621]
   subgrid: output_mask  # optional; a resolved contiguous slice of the input grid
   J: 6                 # optional; otherwise max(1, floor(log2(min(H,W))) - 3)
   transform:
     backend: pytorch_wavelets
     biort: near_sym_b
     qshift: qshift_b
   scale_weights: [1, 1, 1, 1, 1, 1]
   transform_field_chunk_size: 20
   scalers: [general_variable, time_steps]

Without projection, the selected input grid must contain exactly ``H*W`` points
in row-major order. ``subgrid`` accepts ``[start,end]``, with a
null end extending to the last point. ``output_mask`` reuses the trainer's
contiguous-mask resolution; arbitrary scattered extraction and sparse projection
are not part of this subgrid selection. For a different source grid, use the
optional projection described below.

Wavelet scoring collapses the grid dimension, so area weights and all
GRID-bearing scalers (including spatial masks and ``target_grid_weights``) are
unsupported on either source or target grids, even if excluded with
``without_scalers``. Spatial weighting is uniform; non-spatial scalers are
applied after scoring. Non-spatial scaler updates and ``scaler_indices`` remain
available. See :ref:`loss-function-scaling` for general scaler behavior.

By default (``ignore_nans: false`` or ``nan_handling: null``), NaNs propagate through
the transform and may make the loss nonfinite. Set ``nan_handling: strict`` to
exclude each wavelet coefficient whose filter support includes an input that
is NaN in either the prediction or target. Each scale is normalized over its
valid coefficients; propagating validity through the DTCWT requires an
additional transform pass.

Set ``nan_handling: pooled`` to weight coefficients by fractions of valid input
cells. Adaptive average pooling propagates those fractions to each coefficient
resolution, and the score is normalized by the number of valid input cells. In
both modes, a location is missing if either prediction or target is NaN;
infinities are not masked. For backward compatibility, ``ignore_nans: true``
selects ``strict`` when ``nan_handling`` is omitted.

Strict handling is conservative: as filter support widens at coarser levels,
NaNs can invalidate a large fraction of coefficients, depending on their
distribution, particularly for deeper transforms (for example, ``J > 2``).
Pooled handling retains partial
contributions at those levels by weighting them with the pooled validity
fraction.

Projecting onto a rectangular target grid
=========================================

Set ``projection_config`` to interpolate source nodes before the DTCWT.
Projection modes are described in :ref:`spectral-projections` above.
Here, ``grid_shape`` describes the **target** 2D grid on which the wavelet
transform is performed, not the source grid. A fixed
sparse matrix is constructed at initialization and applied to field values on
each forward pass; gradients flow through prediction values, not the fixed
coordinates or interpolation weights.

For example, provide a rectangular target through an existing node builder:

.. code-block:: yaml

   _target_: anemoi.training.losses.DTCWT2DLoss
   grid_shape: [181, 360]
   J: 4
   projection_config:
     target_node_name: wavelet_grid
     node_builder:
       _target_: anemoi.graphs.nodes.NPZFileNodes
       npz_file: /path/to/rectangular-target.npz
       lat_key: latitudes
       lon_key: longitudes
     num_nearest_neighbours: 4
     sigma: 0.02  # illustrative Gaussian bandwidth; choose for your domain

The latitude/longitude arrays in this example must be **paired, flattened
vectors** of length ``181*360``, ordered row by row. ``LatLonNodes`` can likewise
accept paired coordinate lists in degrees; it does not mesh two independent
coordinate axes. The caller must supply a meaningful logical rectangular grid:
matching the point count does not establish the geometry or ordering. Nodes
are not automatically sorted. The provider's ``grid`` shortcut creates a
reduced Gaussian grid, which is not generally suitable as a rectangular target.

The normal training loss factory supplies the model graph and dataset node
name. Direct Python callers must pass ``graph_data`` and, when needed,
``data_node_name`` for graph-backed modes.

When ``subgrid`` is used, it is applied before projection, so matrix columns
must correspond to the selected source nodes in their input order. The loss
checks only the column count and does not slice full-grid matrices automatically.

Wavelet projection defaults to ``row_normalize: true``. Weights must be finite
and nonnegative **before** normalization, and every destination row must have
positive support. With normalization disabled, row sums must already equal one
(``rtol=1e-5``,
``atol=1e-6``). Invalid rows raise an error instead of being filled with zeros.
Normalized rows preserve constants; this is **not** a guarantee of
area-conservative interpolation. KNN also finds distant neighbours outside
geographic coverage: row support alone is not a coverage or extrapolation check.
Choose target extent, resolution, neighbour count and bandwidth deliberately.
Interpolation smooths fields and changes which spatial scales the loss measures.

Projection does not perform missing-value interpolation or remap source masks.
The configured destination defines the regional footprint.

After subgrid selection, fields are gathered and converted to FP32 one chunk at
a time. If configured, projection is applied within each chunk before reshaping
to ``[chunk,1,H,W]``; the full batch is not projected at once.

Compilation and distribution
============================

With ``pytorch_wavelets``, only the tensor scoring kernel on real coefficients
is compiled; the DTCWT transform, input validation, scaler alignment and
distributed collectives remain eager. A fully compilable loss path is planned
once custom Triton DTCWT kernels are available.

``scaler_indices`` selects fields before redistribution, projection and
transformation; matching non-spatial scaler weights follow the same selection
and ordering. Grid-sharded inputs are then transposed to variable shards with
complete grids before spatial subgrid selection and transformation. Only the
small per-variable scores are gathered back.
``transform_prediction_and_target_separately`` and
``transform_field_chunk_size`` control working memory use; separate transforms
are selected automatically above one million selected grid points by default.
Set ``separate_transform_gridpoint_threshold`` to change that threshold.
Band statistics are reduced immediately rather than keeping spatial power and
cross maps alive together.

Chunking bounds the FP32 preparation, projection and transform working buffers,
but not the initial selected-input copies. Autograd can still retain coefficients
across all chunks until backward.


*********
 Scalers
*********

In addition to node scaling, the loss function can also be scaled by a
scaler. The scalers are defined under ``training.scalers.datasets.<dataset>``
and built by
:func:`~anemoi.training.losses.scalers.create_scalers` when the
training module is set up. A user can define whether to include them in
the loss function by setting ``scalers`` in the loss config dictionary.

.. code:: yaml

   # loss function for the model
   training_loss:
      datasets:
         your_dataset_name:
            # loss class to initialise
            _target_: anemoi.training.losses.MSELoss
            scalers: [general_variable, node_weights]

Scalers can be added as options for the loss functions using the
scaler builders in ``training.scalers.datasets.<dataset>``.

``*`` is a valid entry to use all ``scalers`` given. If a scaler is to be
excluded add ``!scaler_name``, i.e. ``['*', '!scaler_1']``, and
``scaler_1`` will not be added.

Tendency Scalers
================

Tendency scalers allow the scaling of prognostic losses by the standard
deviation or variance of the variable tendencies (e.g. the 6-hourly
differences in the data). To floating point precision, this loss scaling
is equivalent to training on tendencies rather than the forecasts
themselves. This approach is particularly useful when training models
that include both slow-evolving variables (e.g., Land/Ocean) and
fast-evolving variables (e.g., Atmosphere), ensuring balanced
contributions to the loss function. When using this option, it is
recommended to set the `general_variable` scaling values close to 1.0
for all prognostic variables to maintain consistency and avoid
unintended bias in the training process.

.. code:: yaml

   # training.scalers.datasets.<dataset>
   stdev_tendency:
      _target_: anemoi.training.losses.scalers.StdevTendencyScaler
   var_tendency:
      _target_: anemoi.training.losses.scalers.VarTendencyScaler

Variable Level Scalers
======================

Variable level scalers allow the user to scale variables by its level,
i.e. model or pressure levels for upper air variables. The variable
level scalers are applied to groups that are defined under
``training.variable_groups``.

For a pressure level scaler applied to all pressure level variables the
configuration would look like this:

.. code:: yaml

   # training.scalers.datasets.<dataset>
   pressure_level:
      # Variable level scaler to be used
      _target_: anemoi.training.losses.scalers.ReluVariableLevelScaler
      group: pl
      y_intercept: 0.2
      slope: 0.001

This will scale all variables in the ``pl`` group by max(0.2, 0.001 *
level), where ``level`` is the pressure level of the variable.

The other variable level scalers, ``LinearVariableLevelScaler``,
``PolynomialVariableLevelScaler`` and ``NoVariableLevelScaler``, take the
same ``slope`` and ``y_intercept`` as ``ReluVariableLevelScaler``:

.. plot:: level_scalers.py
   :align: center
   :caption: Loss weight per pressure level of each variable level scaler, computed with the scaler classes.

Variable Groups
---------------

Define a default group and a list of groups to be used in the variable
level scalers.

.. code:: yaml

   # Variable groups to be used in the variable level scalers
   variable_groups:
      datasets:
         your_dataset_name:
            default: sfc
            pl: [q, t, u, v, w, z]

If working with upper-air variables from variable levels, the
temperature fields start with the variable reference `t` followed by the
level, i.e. `t_500`, `t_850`, etc. Since `t` is specified under variable
group `pl`, all temperature fields are considered group `pl`.

If the datasets are built from mars the variable reference is extracted
from metadata, otherwise it is found by splitting the variable name by
``_`` and taking the first part, see class
``anemoi.training.utils.variables_metadata.ExtractVariableGroupAndLevel``.

If more complex variable groups are required, it is possible to define
the group values as a dictionary, such that the variable's metadata must
contain the key and value pair. See
``anemoi.transform.variables.Variable`` for the metadata attributes that
are available.

.. code:: yaml

   variable_groups:
      datasets:
         your_dataset_name:
            default: sfc
            pl:
               is_pressure_level: True
            z_ml:
               is_model_level: True
               param: 'z'

The list of available metadata attributes is:

-  ``is_pressure_level``: whether the variable is a pressure level,
-  ``is_model_level``: whether the variable is a model level,
-  ``is_surface_level``: whether the variable is on the surface,
-  ``level``: the level of the variable,
-  ``is_constant_in_time``: whether the variable is constant in time,
-  ``is_instantanous``: whether the variable is instantaneous,
-  ``is_valid_over_a_period``: whether the variable is valid over a
   period,
-  ``time_processing``: the time processing type of the variable,
-  ``period``: the variable's period as a timedelta,
-  ``is_accumulation``: whether the variable is an accumulation,
-  ``param``: the parameter name of the variable,
-  ``grib_keys``: the GRIB keys for the variable,
-  ``is_computed_forcing``: whether the variable is a computed
   forcing.

For example, to set a different scaler coefficient for a particular
level, several groups can be defined:

.. code:: yaml

   variable_groups:
      datasets:
         your_dataset_name:
            default: sfc
            pl:
               is_pressure_level: True
            l_50:  # this needs to come first to take priority
               param: ["z"]
               level: [50]
            l:
               param: ["z"]

If metadata is not available, complex variable groups cannot be defined,
and an error will be raised.

If multiple groups are defined for a variable, the first group in the
``variable_groups`` is used. If the variable is not in any group, it is
assigned to the default group.

.. _spectral-loss-scalers:

Spectral Loss Scalers
=====================

Spectral scalers weight the spectral dimension of spectral losses. They
are required whenever using a
spectral loss, because in spectral space that dimension holds spectral
modes rather than grid points. Anemoi-training checks that every
grid-dimension scaler attached to a spectral loss is sized to the
spectral dimension.

Spectral losses sum over the spectral dimension and use these scalers
for normalisation, just as grid-point losses use node weights to
normalise over grid points.

The scale of the loss depends on the transform's coefficients. For
spherical harmonic transforms, the total power across all wavenumbers is
``(4 * pi)**2`` times the area-weighted mean square of the field. This
means that, at perfect coherence, ``SpectralAMSELoss`` is
``(4 * pi)**2`` times the area-weighted MSE. When combining a spectral
loss with other losses, use the scalers or loss weights to account for
this factor.

``n_spectral_modes`` is the number of spectral modes considered by the
loss. It depends on the shape of the loss tensor:

-  Losses that sum over the zonal wavenumber (``PowerSpectrumLoss``,
   ``SpectralAMSELoss``) have one entry per total wavenumber, so use
   ``n_spectral_modes = spectral_dims = truncation + 1``; for
   ``fft2d``/``dct2d``, the number of radial bands, see :ref:`spectral-amse`.
-  Losses that score each coefficient (``SpectralCRPSLoss``,
   ``LogSpectralDistance``, ``FourierCorrelationLoss``) keep the flattened
   ``(L, M)`` array, so use
   ``n_spectral_modes = spectral_dims = (truncation + 1)**2``. The SHT only
   stores ``m >= 0`` on this array and entries with ``m > l`` are unused, so
   these losses count ``m > 0`` twice and ignore ``m > l``. The weights add
   up to ``(truncation + 1)**2``, the number of coefficients in the full
   spectrum, so the scaler gives the mean over all coefficients.

.. note::

   You must know the size of the spectral dimension (``spectral_dims``) produced by your
   loss before configuring these scalers. A mismatch between
   the shape of the scaler and the loss tensor will be caught at
   runtime by the spectral-loss compatibility check, but only after
   model instantiation.

The following spectral scaler is available:

-  :class:`~anemoi.training.losses.scalers.SpectralDimensionScaler`:
   uniform scaling by ``1 / n_spectral_modes`` of ``spectral_dims``-dimensional tensor.

Example: averaging over total wavenumbers for an SHT-based loss that
reduces over the zonal wavenumber (e.g. ``PowerSpectrumLoss`` or
``SpectralAMSELoss``) with ``truncation = 191``
(so :math:`L = 192`):

.. code:: yaml

   # config.training.scalers
   spectral_dim_mean:
      _target_: anemoi.training.losses.scalers.SpectralDimensionScaler
      n_spectral_modes: 192

Then reference it from the loss:

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.PowerSpectrumLoss
            transform: octahedral_sht
            truncation: 191
            nlat: 192 # o96 grid
            scalers: ['pressure_level', 'general_variable', 'spectral_dim_mean']

Custom Scalers
==============

To create a custom scaler, subclass the ``BaseScaler`` and implement the
``get_scaling_values`` method. This method should return an array of the
scaling values. Set ``scale_dims`` to the dimensions that the scaling
values should be applied to.

.. code:: python

   from anemoi.training.losses.scalers import BaseScaler
   from anemoi.training.utils.enums import TensorDim

   class CustomScaler(BaseScaler):
      scale_dims = [TensorDim.GRID]
      def get_scaling_values(self):
         # Custom scaling logic here
         return scaling_values

This scaler will only be instantiated once at the start of training, and
thus cannot adapt throughout batches and epochs. Missing targets use the
loss-level ``ignore_nans`` option.

********************
 Validation Metrics
********************

Validation metrics as defined in the config file at
``config.training.validation_metrics.datasets.<dataset>`` follow the
same initialisation behaviour as the loss function. They are given as a
dictionary keyed by metric name; every metric is calculated and logged
under its name.

Validation metrics can **not** be scaled by scalers across
the variable dimension, but can be by all other scalers.

***********************
 Custom Loss Functions
***********************

Additionally, you can define your own loss function by subclassing
``BaseLoss`` and implementing the ``forward`` method, or by subclassing
``FunctionalLoss`` and implementing the ``calculate_difference``
function. The latter abstracts the scaling, and node weighting, and
allows you to just specify the difference calculation.

.. code:: python

   from anemoi.training.losses.base import FunctionalLoss

   class MyLossFunction(FunctionalLoss):
      def calculate_difference(self, pred, target):
         return (pred - target) ** 2

Then in the config, set ``_target_`` to the class path, and any
additional kwargs to the loss function. The loss schema only accepts the
built-in loss targets, so a custom loss needs ``config_validation: false``
(or an extension of the schema).

*****************
 Combined Losses
*****************

Building on the simple single loss functions, a user can define a
combined loss, one that weights and combines multiple loss functions.

This can be done by referencing the ``CombinedLoss`` class in the config
file, and setting the ``losses`` key to a list of loss functions to
combine. Each of those losses is then initalised just like the other
losses above.

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.combined.CombinedLoss
            losses:
               - _target_: anemoi.training.losses.MSELoss
               - _target_: anemoi.training.losses.MAELoss
            scalers: [general_variable, node_weights]
            loss_weights: [1.0, 0.5]

The ``loss_weights`` scale the individual losses before they are summed;
if they are not set, all losses are weighted equally.

If ``scalers`` is not given in a sub-loss, the scalers of the
``CombinedLoss`` are used for it.

If different scalers are required for each loss, set ``scalers`` in the
individual loss configs. A sub-loss that sets its own ``scalers``
overrides the ones of the ``CombinedLoss``.

.. code:: yaml

   training_loss:
      datasets:
         your_dataset_name:
            _target_: anemoi.training.losses.combined.CombinedLoss
            losses:
               - _target_: anemoi.training.losses.MSELoss
                 scalers: [general_variable, pressure_level, node_weights]
               - _target_: anemoi.training.losses.MAELoss
                 scalers: [node_weights]
            loss_weights: [1.0, 1.0]

.. automodule:: anemoi.training.losses.combined
   :members:
   :no-undoc-members:
   :show-inheritance:

*******************
 Utility Functions
*******************

There is also generic functions that are useful for losses in
``anemoi/training/losses/utils.py``.

``LossGradientScaler`` (in
``anemoi/training/losses/gradient_scaling.py``) rescales the loss
gradients using the formula in
https://arxiv.org/pdf/2306.06079.pdf, section 4.3.2. It is the identity
in the forward pass. In the backward pass it takes, for every (batch,
time) row, the L2 norm of the gradient of each output variable over the
ensemble and grid dimensions, and rescales the gradients so that all
active variables get the same norm. Variables with a zero gradient (for
example outputs the loss does not see, or fully masked observations) are
left at zero and do not take part in the normalisation. For tabular
datasets, where time is folded into the grid axis, the
norm is taken per sample, over all of its time steps. When the
prediction is sharded across the model group, the norms are all-reduced
over the group. Each dataset is rescaled on its own.

It is off by default and is configured under
``training.loss_gradient_scaling``:

.. code:: yaml

   training:
     loss_gradient_scaling:
       enabled: True
       # 1 equalises the gradient norms, 0 leaves the gradients unchanged
       power: 1.0
       # optional cap on the weight of the weakest variable relative to
       # the strongest one
       max_gain: null

The legacy form ``loss_gradient_scaling: True`` is equivalent to
``enabled: True`` with the default ``power`` and ``max_gain``. The
scaler has no state, so it can be switched on or off when resuming from
a checkpoint.

.. warning::

   With ``power: 1`` the per-variable gradient norms are equalised, so
   per-variable loss weights (variable and pressure-level scalers) no
   longer affect the parameter update. Dataset, rollout and node
   weights are unaffected. The reported loss value does not change.

``ScaleTensor`` is a class that can record and apply arbitrary scaling
factors to tensors. It supports relative indexing, combining multiple
scalers over the same dimensions, and is only constructed at
broadcasting time, so the shape can be resolved to match the tensor
exactly.

.. automodule:: anemoi.training.losses.utils
   :members:
   :no-undoc-members:
   :show-inheritance:

***************
 API Reference
***************

Loss classes
============

The loss classes, under the path used in the configuration.

.. autoclass:: anemoi.training.losses.MSELoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.RMSELoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.MAELoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.HuberLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.LogCoshLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.BinaryCrossEntropyLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.CrossEntropyLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.CRPS
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.EnergyScoreLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.GraphEnergyScoreLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.GraphVariogramScoreLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.GraphEdgeCRPSLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.GraphEdgeEnergyScoreLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.FourierCorrelationLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.LogSpectralDistance
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.LogFFT2Distance
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.PowerSpectrumLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.SpectralCRPSLoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.SpectralAMSELoss
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.MultiscaleLossWrapper
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.LossVariableMapper
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.LossGradientScaler
   :members: forward
   :show-inheritance:

.. autoclass:: anemoi.training.losses.aggregate.TimeAggregateLossWrapper
   :members: forward
   :show-inheritance:

.. autofunction:: anemoi.training.losses.get_loss_function

Scaler classes
==============

The scaler classes, under the path used in ``training.scalers``.

.. autofunction:: anemoi.training.losses.scalers.create_scalers

.. autoclass:: anemoi.training.losses.scalers.GeneralVariableLossScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.ReluVariableLevelScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.LinearVariableLevelScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.PolynomialVariableLevelScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.NoVariableLevelScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.StdevTendencyScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.VarTendencyScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.NoTendencyScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.GraphNodeAttributeScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.ReweightedGraphNodeAttributeScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.TimeStepScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.UniformTimeStepScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.LeadTimeDecayScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.VariableMaskingLossScaler
   :show-inheritance:

.. autoclass:: anemoi.training.losses.scalers.SpectralDimensionScaler
   :show-inheritance:
