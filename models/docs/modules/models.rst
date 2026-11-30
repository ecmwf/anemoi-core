########
 Models
########

The models module provides several neural network architectures that
work with graph input data and follow an encoder-processor-decoder
structure.

*********************************
 Encoder-Processor-Decoder Model
*********************************

The model defines a network architecture with configurable encoder,
processor, and decoder components (`Lang et al. (2024a)
<https://arxiv.org/abs/2406.01465>`_).

.. autoclass:: anemoi.models.models.encoder_processor_decoder.AnemoiModelEncProcDec
   :members:
   :no-undoc-members:
   :show-inheritance:

Residual connections (including graph-based truncation) are configured in
the model config; see :ref:`residual-connections` for details.

This base model also encodes and decodes multiple datasets; see
:ref:`usage-multi-dataset` for the ``encoders``/``decoders``,
``latent_aggregator`` and decoder ``target_node_features`` options.

Reproducing the ``AnemoiModelAutoEncoder`` (deprecated)
========================================================

The dedicated ``AnemoiModelAutoEncoder`` has been removed, it is now a
configuration of ``AnemoiModelEncProcDec``. The autoencoder reconstructs
its output from the input **forcings and coordinates** instead of the
encoded latent. Reproduce it with two changes:

#. In the **data** config, declare every variable as a *forcing* and/or a
   *diagnostic* — leave nothing prognostic. With no prognostic
   variables, the residual skip connection has no state to carry over
   and is effectively a no-op, so no special residual class is needed.
#. In the **model** config, set the decoder ``target_node_features`` to
   ``[forcings, coordinates]`` (the base model default is
   ``[encoded_data]``).

.. code:: yaml

   decoders:
     global:
       datasets: [era5]
       # AutoEncoder behaviour: reconstruct from forcings + coordinates.
       target_node_features: [forcings, coordinates]
       mapper:
         _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
         # ... mapper configuration

See :ref:`usage-multi-dataset` for the full list of target features.

Decoder processors
==================

A decoder can run processors of its own around its mapper. Its mapper is
then a ``BackwardMapperWithProcessors``, which holds the backward mapper as
``mapper`` and two optional processors:

-  ``hidden_processor`` runs on the hidden mesh before the mapper, with
   the latent's number of channels.

-  ``output_processor`` runs on the output grid after the mapper. The
   mapper's output layer (LayerNorm and Linear, or an MLP for the GNN
   mapper) then projects onto the processor's ``num_channels``, so the
   processor can be narrower than the latent, and a LayerNorm and Linear
   head maps the processor output onto the output variables.
   ``initialise_data_extractor_zero`` on the mapper then sets this head
   to zero.

Both take any processor (``TransformerProcessor``,
``GraphTransformerProcessor``, ``GNNProcessor``,
``PointWiseMLPProcessor``). A graph processor needs edges from its node
set to itself in the graph: ``hidden -> hidden`` for the hidden
processor, ``data -> data`` for the output processor. A
``GraphTransformerProcessor`` needs one fixed edge set, so it is limited
to decoders with a single target dataset and static edges. The
hierarchical model does not support decoder processors.

A conditioning of the decoder, such as the noise level of a transport
model, reaches every stage: the hidden processor gets the conditioning
on the hidden mesh, the mapper both, and the output processor the
conditioning on the output grid. The ensemble model conditions its
decoders when it has a ``decoder_noise_injector`` (see below).

.. code:: yaml

   decoders:
     "0":
       target_datasets: [data]
       mapper:
         _target_: anemoi.models.layers.mapper.BackwardMapperWithProcessors
         hidden_processor:   # optional, on the hidden mesh
           _target_: anemoi.models.layers.processor.TransformerProcessor
           num_channels: ${model.num_channels}
           num_layers: 2
           # ... processor configuration
         mapper:
           _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
           # ... mapper configuration
         output_processor:   # optional, on the output grid
           _target_: anemoi.models.layers.processor.GraphTransformerProcessor
           num_channels: 256
           num_layers: 2
           trainable_size: 0
           sub_graph_edge_attributes: ${model.attributes.edges}
           # ... processor configuration

   # graph config: edges for the output processor
   edges:
     - source_name: data
       target_name: data
       edge_builders:
         - _target_: anemoi.graphs.edges.KNNEdges
           num_nearest_neighbours: 8
       attributes: ${graph.attributes.edges}

******************************************
 Ensemble Encoder-Processor-Decoder Model
******************************************

The ensemble model architecture implementing the AIFS-CRPS approach
`Lang et al. (2024b) <https://arxiv.org/abs/2412.15832>`_.

Key features:

#. Based on the base encoder-processor-decoder architecture
#. Injects noise in the processor for each ensemble member using
   :class:`anemoi.models.layers.normalization.ConditionalLayerNorm`

#. Optionally conditions the decoders on noise too. With a
   ``decoder_noise_injector`` the model draws independent noise for
   every target row; each decoder is then conditioned on the processor
   noise on the hidden mesh and on this noise on the output grid, in
   every stage of a ``BackwardMapperWithProcessors``. The decoder layer
   norms must then be ``ConditionalLayerNorm``, and the
   ``noise_injector`` must be a ``NoiseConditioning`` with the same
   ``noise_channels_dim``.

   .. code:: yaml

      model:
        decoder_noise_injector:
          _target_: anemoi.models.layers.ensemble.NoiseConditioning
          noise_std: 1
          noise_channels_dim: ${model.noise_injector.noise_channels_dim}
          noise_mlp_hidden_dim: 32
          layer_kernels:
            Activation:
              _target_: torch.nn.GELU

.. autoclass:: anemoi.models.models.ens_encoder_processor_decoder.AnemoiEnsModelEncProcDec
   :members:
   :no-undoc-members:
   :show-inheritance:

For the training-side CRPS setup, including loss, truncation, and
ensemble-specific configuration changes, see
:ref:`anemoi-training:ensemble-crps-training`.

**********************************************
 Hierarchical Encoder-Processor-Decoder Model
**********************************************

This model extends the standard encoder-processor-decoder architecture
by introducing a **hierarchical processor**.

Key features:

#. Requires a predefined list of hidden nodes, `[hidden_1, ...,
   hidden_n]`

#. Nodes must be sorted to match the expected flow of information `data
   -> hidden_1 -> ... -> hidden_n -> ... -> hidden_1 -> data`

#. Supports hierarchical level processing through the
   `enable_hierarchical_level_processing` configuration. This argument
   determines whether a processor is added at each hierarchy level or
   only at the final level.

#. Channel scaling: `2^n * config.num_channels` where `n` is the
   hierarchy level

By default, the number of channels for the mappers is defined as `2^n *
config.num_channels`, where `n` represents the hierarchy level. This
scaling ensures that the processing capacity grows proportionally with
the depth of the hierarchy, enabling efficient handling of data.

The transitions between hierarchy levels are configured with two
dedicated mappers, ``upscale_mapper`` and ``downscale_mapper``, in
addition to the ``encoders`` / ``decoders`` that map between the data
nodes and the first hidden level:

-  ``upscale_mapper``: maps from a lower level to a higher level in the
   hierarchy (a forward mapper).
-  ``downscale_mapper``: maps from a higher level back to a lower level
   (a backward mapper).

.. code:: yaml

   model:
     model:
       _target_: anemoi.models.models.AnemoiModelEncProcDecHierarchical
       hidden_nodes_name: [hidden_1, hidden_2, hidden_3]
     enable_hierarchical_level_processing: True
     level_process_num_layers: 2

     upscale_mapper:
       _target_: anemoi.models.layers.mapper.GraphTransformerForwardMapper
       # ... mapper configuration
     downscale_mapper:
       _target_: anemoi.models.layers.mapper.GraphTransformerForwardMapper
       # ... mapper configuration

.. autoclass:: anemoi.models.models.hierarchical.AnemoiModelEncProcDecHierarchical
   :members:
   :no-undoc-members:
   :show-inheritance:
