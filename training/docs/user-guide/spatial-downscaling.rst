.. _spatial-downscaling:

#####################
 Spatial Downscaling
#####################

A spatial downscaler predicts a high-resolution dataset (``hres``) from
a low-resolution dataset (``lres``) and high-resolution forcings such as
the land-sea mask. Before it reaches the model, ``lres`` is projected
onto the ``hres`` grid, so both datasets share the same nodes.

Most fields are learned as a correction on top of the projected
low-resolution field:

.. math::

   y_{\text{hres}} = \text{proj}(x_{\text{lres}}) + \Delta

The model learns the correction :math:`\Delta`, called the *tendency*,
with an EDM diffusion objective. Fields with no meaningful
low-resolution counterpart, such as precipitation, can be learned
directly instead.

*************
 Quick start
*************

The ``spatial_downscaler`` config sets up a working downscaler for
``2t``, ``10u``, ``10v`` and ``tp``. You only need to point it to your
data:

.. code:: yaml

   # my_downscaler.yaml
   defaults:
   - spatial_downscaler
   - _self_

   system:
     input:
       # High-resolution dataset: forcings and the fields to downscale.
       dataset: /path/to/hres.zarr
       # Low-resolution dataset.
       dataset_lres: /path/to/lres.zarr
       # Sparse matrix (.npz) projecting the lres grid onto the hres grid.
       truncation: /path/to/lres_to_hres.npz
       # Normalisation statistics of the tendencies hres - lres (.npz).
       tendency_statistics_file: /path/to/tendency_statistics.npz

.. code:: bash

   anemoi-training train --config-name=my_downscaler.yaml

See `Input files`_ for the format of the two ``.npz`` files.

***************
 Configuration
***************

The ``spatial_downscaler`` config composes the ``downscaling`` data,
dataloader, graph and training configs, the
``graphtransformer_transport_downscaler`` model and the
``spatial_downscaler`` task. The main settings are:

.. code:: yaml

   data:
     datasets:
       lres:
         # Read only: every variable is a forcing (input only).
         forcing: [2t, 10u, 10v, tp]
         diagnostic: []
         # Projects lres onto the hres grid before it reaches the model.
         spatial_processor:
           _target_: anemoi.models.preprocessing.cross_grid_projector.CrossGridProjector
           file_path: ${system.input.truncation}
           row_normalize: True
       hres:
         # Inputs: high-resolution forcings.
         forcing: [cos_latitude, cos_longitude, sin_latitude, sin_longitude,
                   cos_julian_day, cos_local_time, sin_julian_day, sin_local_time, lsm]
         # Outputs only: the model never sees the high-resolution truth.
         diagnostic: [2t, 10u, 10v, tp]

   dataloader:
     training:
       datasets:
         hres:
           tendency_statistics_file: ${system.input.tendency_statistics_file}

   model:
     model:
       _target_: anemoi.models.models.AnemoiTransportTendModelEncProcDec
     encoders:
       inputs:
         # lres and hres sit on the same nodes: their channels are
         # concatenated node by node and encoded together. The first
         # source owns the encoder edges.
         source_datasets: [lres, hres]
         dataset_fusing_strategy: concat_channels
     decoders:
       hres:
         target_datasets: [hres]
         target_node_features: [encoded_data]
     # Learn hres as a tendency against lres: {predicted: reference}.
     tendency_reference:
       hres: lres
     # hres outputs learned directly as states, not as tendencies.
     state_variables:
       hres: [tp]
     # The reference is taken from lres's own residual connection.
     # "matching" pairs output step i with lres input step i.
     residual:
       datasets:
         lres:
           _target_: anemoi.models.layers.residual.SkipConnection
           step: matching

   task:
     _target_: anemoi.training.tasks.SpatialDownscaler
     # Times of the snapshots. Output step i is valid at the time of
     # input step i.
     offsets: ["0H"]

``concat_channels`` requires the sources to share their grid, which is
why the graph builds the ``lres`` and ``hres`` data nodes on the ``hres``
grid. See :ref:`anemoi-models:usage-multi-dataset` for the encoder fusion
strategies.

Choosing variable roles
=======================

-  Declare every variable of ``lres`` as ``forcing``, so that it is
   only read.

-  Declare the inputs of ``hres`` as ``forcing`` and the fields to
   downscale as ``diagnostic``. ``hres`` cannot have prognostic
   variables: its inputs are valid at the output times, so a prognostic
   variable would give the model its target. A variable that is in
   neither list defaults to prognostic, so list every variable.

-  Each ``hres`` output is learned in one of two ways:

   -  as a **tendency** against ``lres``, if ``lres`` has an input with
      the same name (``2t``, ``10u``, ``10v``);
   -  as a **state**, if it is listed in ``model.state_variables``
      (``tp``).

   An output that is neither raises an error when the model is built.

-  Learn bounded fields as states. Output constraints and remappings
   act on states, not on tendencies. In the default config, ``tp`` is
   normalised with ``std`` and bounded at 0 by a ``relu``
   post-processor:

   .. code:: yaml

      data:
        datasets:
          hres:
            processors:
              normalizer:
                _target_: anemoi.models.preprocessing.normalizer.InputNormalizer
                config:
                  default: "mean-std"
                  std: [tp]
              postprocessor:
                _target_: anemoi.models.preprocessing.postprocessor.Postprocessor
                config:
                  default: "none"
                  relu: [tp]

``lres`` and ``hres`` have their own normalisers, so they can be
normalised differently.

Several snapshots
=================

With several ``offsets``, each sample holds several snapshots, and each
is downscaled from the ``lres`` snapshot at the same time. The offsets
must be distinct and evenly spaced, and ``lres`` needs the
``SkipConnection`` with ``step: matching``:

.. code:: yaml

   task:
     offsets: ["0H", "6H"]

With a single snapshot, ``step: -1`` also works.

*************
 Input files
*************

Projection matrix (``system.input.truncation``)
   A sparse matrix in ``.npz`` format that maps the ``lres`` grid onto
   the ``hres`` grid. It is read by the ``CrossGridProjector`` of
   ``lres``.

Tendency statistics (``system.input.tendency_statistics_file``)
   The tendencies ``hres - proj(lres)`` are normalised with their own
   statistics. These depend on both datasets and on the projection, so
   they are not part of either dataset. The ``.npz`` file has ``mean``,
   ``minimum``, ``maximum`` and ``stdev`` entries, each a
   ``{variable: value}`` mapping. Only the variables learned as
   tendencies need entries. The same statistics are used for every
   snapshot.

**********
 Plotting
**********

The default diagnostics only plot ``hres``. The projected ``lres`` field
is shown as the input, so the increment panel shows the predicted
tendency and the persistence-error panel shows the true tendency.

*************
 Limitations
*************

The spatial downscaler currently supports:

-  the EDM diffusion objective with the tendency transport model
   (``AnemoiTransportTendModelEncProcDec``);
-  a single downscaled dataset.

Flow matching, deterministic and CRPS-ensemble downscalers, and
imputers on ``hres`` are not supported or not yet tested. The projection
has no NaN handling, so missing values in ``lres`` spread to their
neighbours.

**********
 See also
**********

-  :ref:`tasks target` for the ``SpatialDownscaler`` task.
-  :ref:`tendencies-against-another-dataset` for details on
   ``tendency_reference`` and ``state_variables``.
-  :ref:`anemoi-models:residual-connections` for the ``SkipConnection``
   options.
