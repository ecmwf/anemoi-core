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

Staged decoders
===============

A decoder can decode in stages. Its mapper is then a
``StagedBackwardMapper``, which runs a list of stages in order. Each
stage is either:

-  ``processor``: runs on the nodes the features are on. Any processor
   works (``TransformerProcessor``, ``GraphTransformerProcessor``,
   ``GNNProcessor``, ``PointWiseMLPProcessor``), and its
   ``num_channels`` must match the width of the features it receives.

-  ``mapper`` with ``nodes``: moves the features onto the node set
   ``nodes``, or ``target`` for the dataset being decoded. A named node
   set must have fixed nodes in the static graph: a mesh without data,
   a gridded dataset or the hidden mesh. It must not be a dataset the
   decoder decodes; those are reached with ``target``. A mapper onto
   the node set the features are already on changes their width only;
   a ``PointWiseBackwardMapper`` can do only that.

The chain starts on the hidden mesh, maps onto ``target`` once and
stays there. A mapper produces the width of the processor after it, or
its own ``num_channels`` when a mapper follows. Every backward mapper
projects the features it receives onto its own ``num_channels`` when
their width differs, so a mapper can work narrower than the stage
before it. If the last stage is a processor, a LayerNorm
and a Linear head map its features onto the output variables;
otherwise the last mapper does. A narrow processor on the output grid
is therefore cheap: the mapper before it (its output layer is a
LayerNorm and Linear, or an MLP for the GNN mapper) projects onto the
processor's width. ``initialise_data_extractor_zero`` may only be set
on the last mapper, where it sets the layer that makes the predictions
to zero.

A mapper onto a node set without data gives its nodes the sine and
cosine of their coordinates and their ``node_trainable_parameters`` as
destination features. Graph processors and graph mappers need edges in
the graph between the node sets they connect, and every stage uses its
own edges, separate from those of the main processor. The mapper onto the
target nodes uses the edges from the node set before it, so once a
decoder passes through a mesh its ``hidden -> data`` edges are no longer
used. A ``GraphTransformerProcessor`` needs one fixed edge set, so on
the target nodes it is limited to decoders with a single gridded
dataset. The hierarchical model does not support staged decoders.

A conditioning of the decoder, such as the noise level of a transport
model, reaches every stage: each stage gets the conditioning on the node
sets it runs on or connects. The transport model uses the same noise
level on every node set. The ensemble model conditions its decoders
when it has a ``decoder_noise_injector`` (see below); it draws its noise
on a named node set separately for each dataset the decoder decodes.

This decoder processes on the hidden mesh, maps onto a finer mesh
``n320`` without data, processes there and maps onto the target nodes:

.. code:: yaml

   decoders:
     "0":
       target_datasets: [data]
       mapper:
         _target_: anemoi.models.layers.mapper.StagedBackwardMapper
         stages:
           - processor:   # on the hidden mesh
               _target_: anemoi.models.layers.processor.TransformerProcessor
               num_channels: ${model.num_channels}
               num_layers: 2
               # ... processor configuration
           - mapper:      # hidden -> n320, out to the next processor's width
               _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
               # ... mapper configuration
             nodes: n320
           - processor:   # on n320
               _target_: anemoi.models.layers.processor.GraphTransformerProcessor
               num_channels: 256
               num_layers: 2
               trainable_size: 0
               sub_graph_edge_attributes: ${model.attributes.edges}
               # ... processor configuration
           - mapper:      # n320 -> target, out to the output variables
               _target_: anemoi.models.layers.mapper.GraphTransformerBackwardMapper
               num_channels: 256
               # ... mapper configuration
             nodes: target

   # graph config: the n320 nodes and the edges of the stages
   nodes:
     n320:
       node_builder: ...
   edges:
     - {source_name: hidden, target_name: n320, edge_builders: [...], attributes: ${graph.attributes.edges}}
     - {source_name: n320, target_name: n320, edge_builders: [...], attributes: ${graph.attributes.edges}}
     - {source_name: n320, target_name: data, edge_builders: [...], attributes: ${graph.attributes.edges}}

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
   every target row and for every node of the node sets a staged decoder
   maps onto; each decoder is then conditioned on the processor noise on the
   hidden mesh and on this noise elsewhere, in every stage of a
   ``StagedBackwardMapper``. The decoder layer norms must then be
   ``ConditionalLayerNorm``, and the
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
