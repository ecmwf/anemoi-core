.. _usage-bounding:

##########
 Bounding
##########

Boundings constrain the predictions of the model to a physically
sensible range, for example to stop total precipitation going negative.
They are the last operation on the model output: after the decoder and
the residual connection, and before the loss and the postprocessor.

A bounding is a small, parameter-free ``nn.Module`` configured under the
``bounding`` key of the model config, **per dataset** and **in the order
they are applied**:

.. code:: yaml

   bounding:
     datasets:
       data: # dataset name
         - _target_: anemoi.models.layers.bounding.ReluBounding
           variables: [tp]
         - _target_: anemoi.models.layers.bounding.FractionBounding
           variables: [cp]
           min_val: 0
           max_val: 1
           total_var: tp

Each entry is instantiated with Hydra, so ``_target_`` is the class and
the other keys are its arguments. The entries are validated at start-up
against the schemas in ``anemoi.models.schemas.bounding``. A dataset
without an entry is simply not bounded.

.. note::

   Boundings act on the **normalised** model output, i.e. before the
   postprocessor converts it back to physical units. A threshold of ``0``
   in a bounding that does not take a ``normalizer`` is a threshold of
   ``0`` in normalised space. This is physical zero only for variables
   whose normalisation does not shift the data (``std``, ``max`` or
   ``none``, but not ``mean-std`` or ``min-max``). For anything else use
   one of the *normalised* boundings below, which take the threshold in
   physical units.

*************************
 Available boundings
*************************

All boundings take ``variables``, the list of variables they apply to.
Except for ``SigmoidBounding``, ``SoftmaxBounding`` and
``ForcingMaskBounding``, each has a
*leaky* counterpart which replaces the hard cut by a small slope (0.01)
outside the allowed range, so that gradients still flow there during
training.

.. list-table::
   :header-rows: 1
   :widths: 28 20 52

   -  -  Class
      -  Extra arguments
      -  Effect

   -  -  ``ReluBounding``
      -  none
      -  ``max(x, 0)`` in normalised space.

   -  -  ``SigmoidBounding``
      -  ``min_val`` (0), ``max_val`` (1)
      -  ``min_val + (max_val - min_val) * sigmoid(x)``, mapping to the
         open interval ``(min_val, max_val)`` in normalised space. Useful
         for probabilities, e.g. with a binary cross-entropy loss.

   -  -  ``SoftmaxBounding``
      -  none
      -  Softmax over the listed variables, the classes of one
         categorical variable (e.g. ``ptype_rain``, ``ptype_snow`` and
         ``ptype_sleet`` for precipitation type), so that they are positive
         and sum to one. For use with ``CrossEntropyLoss``. Each categorical
         variable needs its own entry.

   -  -  ``NormalizedReluBounding``
      -  ``min_val``, ``normalizer``
      -  ``max(x, min_val)``, with ``min_val`` given in **physical
         units** and normalised with the given method.

   -  -  ``HardtanhBounding``
      -  ``min_val``, ``max_val``
      -  Clamps ``x`` to ``[min_val, max_val]`` in normalised space.

   -  -  ``NormalizedHardtanhBounding``
      -  ``min_val``, ``max_val``, ``normalizer``
      -  Clamps ``x`` to ``[min_val, max_val]``, with the limits given in
         **physical units** and normalised with the given method.

   -  -  ``FractionBounding``
      -  ``min_val``, ``max_val``, ``total_var``
      -  Clamps ``x`` to ``[min_val, max_val]`` and multiplies it by
         ``total_var``, so the variable is a fraction of another.

   -  -  ``ForcingMaskBounding``
      -  ``mask``, ``normalizer``, ``fill_value``
      -  Sets the variables to ``fill_value`` where ``mask`` is true,
         see :ref:`usage-bounding-forcing-mask`.

Leaky counterparts: ``LeakyReluBounding``, ``NormalizedLeakyReluBounding``,
``LeakyHardtanhBounding``, ``NormalizedLeakyHardtanhBounding`` and
``LeakyFractionBounding``.

``normalizer`` is a list with one normalisation method per variable
(``mean-std``, ``std``, ``min-max``, ``max`` or ``none``), and should be
the method the variable is normalised with in the data config. ``min_val``
is a list with one value per variable. For example, to keep the sea
surface temperature above the freezing point of sea water:

.. code:: yaml

   - _target_: anemoi.models.layers.bounding.NormalizedReluBounding
     variables: [sst]
     min_val: [-2] # physical units
     normalizer: [mean-std]

``NormalizedHardtanhBounding`` takes ``max_val`` the same way, one physical
value per variable. For example, to keep sea ice concentration in ``[0, 1]``:

.. code:: yaml

   - _target_: anemoi.models.layers.bounding.NormalizedHardtanhBounding
     variables: [siconc]
     min_val: [0] # physical units
     max_val: [1]
     normalizer: [mean-std]

Fractions
=========

``FractionBounding`` is meant for variables that are a part of another,
such as convective precipitation (``cp``) as a fraction of total
precipitation (``tp``). Because the result is multiplied by the
**already bounded** ``total_var``, the bounding of ``total_var`` must
come **before** it in the list. As the product is taken in normalised
space, ``cp`` and ``tp`` should share the same normalisation, e.g. both
``std``, with the ``cp`` statistics remapped to those of ``tp``.

.. _usage-bounding-forcing-mask:

*****************************************
 Setting values where a forcing is true
*****************************************

``ForcingMaskBounding`` forces variables to a fixed value wherever a
condition on the **output-time forcings** holds. The other boundings only
look at the prediction; this one also needs the forcings of the time
being predicted, which the model passes to it. It is useful when a
variable is known to be exactly zero under some condition that the model
would otherwise have to learn, e.g. accumulated solar radiation
during the night.

.. code:: yaml

   bounding:
     datasets:
       data:
         - _target_: anemoi.models.layers.bounding.ForcingMaskBounding
           variables: [ssr, ssrd, fdir]
           normalizer: [mean-std, mean-std, mean-std]
           fill_value: 0.0 # physical units, the default
           mask:
             _target_: anemoi.models.layers.forcing_functions.NoSunlightInWindow
             window: 6h # the model's output timestep

``fill_value`` is in physical units and is normalised with
``normalizer``, in the same way as ``min_val`` of
``NormalizedReluBounding``. The forcings used by ``mask`` must be
forcings of the dataset. If the model does not provide the output-time
forcings, for example because the task has no target forcings,
``ForcingMaskBounding`` raises a ``ValueError``.

Masks
=====

``mask`` is the config of a callable that takes the output-time forcings
and returns a boolean tensor of shape ``(batch, time, ensemble, grid)``.
The masks in :mod:`anemoi.models.layers.forcing_functions` are:

``NoSunlightInWindow(window, normalizer="none")``
   True where the sun was down for the whole window ``[t - window, t]``
   before each output time ``t``. It is meant for radiation accumulated
   over ``window``, which is the output timestep of the model, and must be
   a whole number of hours. The insolation is evaluated every hour of the
   window, so a short day inside a long window is not missed. It is computed
   from the ``cos_julian_day``, ``sin_julian_day``, ``cos_local_time`` and
   ``sin_local_time`` forcings, which therefore must all be forcings of the
   dataset, and from the latitudes of the grid.

``ForcingCondition(name, operator="le", threshold=0.0, normalizer="none")``
   True where ``forcing <operator> threshold``, for any forcing of the
   dataset, with ``operator`` one of ``lt``, ``le``, ``gt`` or ``ge`` and
   ``threshold`` in physical units. For example, to zero a variable over
   the sea:

   .. code:: yaml

      mask:
        _target_: anemoi.models.layers.forcing_functions.ForcingCondition
        name: lsm
        operator: lt
        threshold: 0.5

``normalizer`` of a mask is the normalisation method of the forcings it
reads, so that they can be converted back to physical units. Any other
callable with the same signature can be used as a mask.

.. note::

   The mask is applied to the predictions, so the loss and the validation
   metrics see the forced values. The forced points still contribute to
   the loss, unlike points removed with the imputer, which only acts on
   NaNs already present in the data.

*********************
 Writing a bounding
*********************

A new bounding subclasses ``BaseBounding`` and implements ``bound``,
which modifies the columns ``indices`` of the data tensor in place and
returns it. A bounding that normalises physical limits subclasses
``BaseNormalizedBounding`` instead, which checks the normalizer and
normalises those limits. To make it available in a config, add a schema to
``anemoi.models.schemas.bounding`` and to the ``BoundingSchema`` union.
A bounding that needs the output-time forcings sets
``uses_target_forcings = True`` and takes ``target_forcings`` in
``forward``; the model then passes them on, see
:func:`~anemoi.models.layers.bounding.apply_boundings`.

See :doc:`../modules/layers` for the API reference.
