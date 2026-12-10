########
 Models
########

The user can pick between different model types when using
anemoi-training:


**Model Types:**

#. Graph Neural Network (GNN)
#. Graph Transformer Neural Network
#. Transformer Neural Network
#. Point-wise Multilayer Perceptron

These choices (the processor and the encoder/decoder layers) are
combined with a model class, set in ``model.model._target_``:

-  ``AnemoiModelEncProcDec``: the deterministic encoder-processor-decoder
   model;
-  ``AnemoiEnsModelEncProcDec``: the ensemble model, which conditions the
   processor on noise (see :ref:`ensemble-crps-training`);
-  ``AnemoiTransportModelEncProcDec`` and
   ``AnemoiTransportTendModelEncProcDec``: models for diffusion and flow
   matching, predicting states or tendencies (see
   :ref:`diffusion-training`);
-  ``AnemoiModelEncProcDecHierarchical``: a hierarchical model with
   several processing levels (``config/hierarchical.yaml``).

The model types specify the model architecture and can be chosen
independently of the model task. Currently, all models have a
Encoder-Processor-Decoder structure, with physical data being encoded on
to a latent space where the processing takes place.

For a more detailed read on connections in Graph Neural Networks,
`Velickovic (2023) <https://arxiv.org/pdf/2301.08210>`_ is recommended.

For detailed instructions on creating models, see the
:ref:`anemoi-models:usage-create-model`.


************
 Processors
************

The processor is the part of the model that performs the computation on
the latent space. The processor can be chosen to be a GNN,
GraphTransformer, Transformer or Point-wise MLP.

GNN
===

The GNN structure is similar to that used in Keisler (2022) and Lam et
al. (2023).

The physical data is encoded on to a multi-mesh latent space of
decreasing resolution. This multi-mesh is defined by the graph given in
``config.system.input.graph``.

.. figure:: ../images/gnn-encoder-decoder-multimesh.jpg
   :width: 500
   :align: center

   GNN structure

On the processor grid, information passes between the node embeddings
via simultaneous multi-message-passing. The messages received from
neighboring nodes are a function of their embeddings from the previous
layer and are aggregated by summing over the messages received from
neighbours. The data is then decoded by the decoder back to a single
resolution grid.

Graph Transformer
=================

The GraphTransformer uses convolutional multi-message passing on the
processor. In this case, instead of the messages from neighbouring nodes
being weighted equally (as in the case for GNNs), the GNN can learn
which node embeddings are important and selectively weight those more
through learning the `attention weight` to give to each embedding.

Note that here, the processor grid is a single resolution which is
coarser than the resolution of the base data.

Transformer
===========

The Transformer uses a multi-head self attention on the processor. On
GPUs it runs Anemoi's Triton attention implementation; PyTorch's scaled
dot product attention runs it anywhere, including on CPUs.

The attention windows are chosen in such a way that a complete grid
neighbourhood is always included (see Figure below). Like with the
GraphTransformer, the processor grid is a single resolution which is
coarser than the resolution of the base data.

.. figure:: ../images/global-sliding-window-attention.png
   :width: 500
   :align: center

   Attention windows (grid points highlighted in blue) for different grid points (red).

.. note::

   The Transformer does not require a subgraph.

.. _neighbourhood-attention:

Neighbourhood attention
-----------------------

Each query attends only to nearby points on the sphere. The grid
defines the neighbourhood, which covers roughly the same area near the
poles as at the equator.

The Triton kernels visit only the keys in each neighbourhood, so time
and memory grow with the number of keys per query.

.. list-table:: Processor keys (coloured) for the query marked by the black ring.
   :widths: 50 50

   -  -  .. figure:: ../images/neighbourhood-attention/processor-graph-transformer.png
            :width: 280

            GraphTransformer with edges from a multi-scale graph

      -  .. figure:: ../images/neighbourhood-attention/processor-sliding-window.png
            :width: 280

            Transformer, sliding window

   -  -  .. figure:: ../images/neighbourhood-attention/processor-octahedral.png
            :width: 280

            Neighbourhood attention, octahedral grid

      -  .. figure:: ../images/neighbourhood-attention/processor-icosahedral.png
            :width: 280

            Neighbourhood attention, refined icosahedron

Choose the grid family that matches your nodes.

-  ``octahedral``: octahedral reduced Gaussian grids such as O96 and O48.
   A query attends to ``kernel_size[0]`` latitude rows centred on its own
   row and, in each of them, to the ``kernel_size[1]`` points nearest in
   longitude. Both values must be odd. Near the poles, a row that is no
   longer than ``kernel_size[1]``, or that is reached over the pole, is
   taken whole.

-  ``healpix``: HEALPix grids use the same neighbourhood as
   ``octahedral``. Set ``nest_ordering: False`` in ``HEALPixNodes`` for
   ring ordering. With nested ordering, each layer reorders the points.

-  ``icosahedral``: the processor can use a refined icosahedron. Each node
   attends to the nodes within ``radius`` hops. Away from the twelve
   corners of the icosahedron that is 37, 91 and 169 nodes for a radius
   of 3, 5 and 7. Build the hidden nodes with ``TriNodes`` and
   ``ordering: diamonds``. The encoder and decoder cannot use this
   neighbourhood, so use other mappers there, for example
   GraphTransformers.

This processor uses a 7 by 13 neighbourhood on an octahedral grid.

.. code:: yaml

   model:
     processor:
       attention_implementation: neighbourhood
       window_size: null
       neighbourhood:
         grid: octahedral
         kernel_size: [7, 13]
         backend: triton

``backend: triton`` runs the attention kernels on GPUs. The number of
channels per head must be a power of two and at least 16.
``backend: sdpa`` uses PyTorch attention with a mask and is only suitable
for small grids, for example tests on CPUs. Without a neighbourhood,
``attention_implementation: scaled_dot_product_attention`` with
``window_size: null`` attends to the whole grid.

On large ``octahedral`` and ``healpix`` grids, use ``num_bands`` to split
the query rows into bands. Processing one band at a time saves memory
and gives the same result.

On a refined icosahedron, specify the neighbourhood with ``radius`` in
place of ``kernel_size``.

.. code:: yaml

   neighbourhood:
     grid: icosahedral
     radius: 5
     backend: triton

The Transformer encoder and decoder can use neighbourhood attention
between two octahedral grids or two HEALPix grids. Each query attends
to nearby rows on the other grid. For O96 data and O48 hidden nodes,
use the ``encoder_decoder_only`` graph and build the hidden nodes with
``ReducedGaussianGridNodes`` and ``grid: o48``.

.. list-table:: Encoder keys (coloured) for the query marked by the black ring.
   :widths: 50 50

   -  -  .. figure:: ../images/neighbourhood-attention/mapper-graph-transformer.png
            :width: 200

            GraphTransformer, graph edges

      -  .. figure:: ../images/neighbourhood-attention/mapper-octahedral.png
            :width: 200

            Neighbourhood attention, octahedral grids

See ``transformer_neighbourhood.yaml`` for a complete model configuration
that uses neighbourhood attention in the encoder, processor and decoder.

When the model is built, it checks that the node coordinates form a
grid of the selected family. Hidden meshes and gridded datasets supply these
coordinates. In tabular datasets such as observations, positions vary
between samples. Components that use those nodes cannot use neighbourhood
attention.

Rotary embeddings
-----------------

The attention kernels compare queries and keys by content alone. Rotary
embeddings rotate the queries and keys through angles determined by
their positions on the sphere. The score then depends on the position
of the key relative to the query. Edge features serve the same purpose
in the GraphTransformer.

All attention implementations in the Transformer processor, encoder and
decoder support rotary embeddings. The following example configures
them for the processor.

.. code:: yaml

   model:
     processor:
       rotary_embeddings:
         max_frequency: 10000
         backend: triton

``max_frequency`` is the highest frequency, in radians per Earth radius.
Its wavelength is 40,000 km / ``max_frequency``, so with 10000 the
shortest wavelength is about 4 km. The frequencies do not depend on the
grid, so the embeddings carry over to other resolutions.

Use ``backend: triton`` for the Triton rotation kernel on GPUs or
``backend: torch`` for PyTorch on any device. Both require node coordinates when
the model is built. Set ``rotary_embeddings: null`` to turn off rotary
embeddings.

Point-wise MLP
==============

The Point-wise MLP applies the same multilayer perceptron independently
to each node. Results for each node are not conditioned on other nodes,
as there is no message passing or interaction between nodes.

.. note::

   The Point-wise MLP does not require a subgraph.

*******************
 Encoders/Decoders
*******************

The encoders and decoders can be chosen to be GNNs, GraphTransformers,
or Transformers. This choice is independent of the processor, but
currently the encoders and decoders must be the same model type otherwise
the code will break.

*******************
 Switchable Layers
*******************

Layer kernels provide a flexible mechanism to customize the
implementation of linear layers and layer normalization in different
parts of the model (encoder, processor, decoder) through the
``config.yaml``.

This allows you to switch out the default layers with alternative
implementations, such as different activation functions or normalization
techniques, without modifying the underlying model code. This is done by
specifying the desired layer implementations in the configuration file
under the ``layer_kernels`` section.

For detailed information and examples, see
:ref:`anemoi-models:layer-kernels`.

.. _usage-field_truncation:

******************
 Field Truncation
******************

Field truncation is a form of the residual (skip) connection, applied in
every forward pass: the skip-connection data are coarse-grained and
reconstructed before they are added to the model output. This smooths
the skipped connection data, which helps maintain stability during
autoregressive rollout. The same truncation matrices can also be used
for multi-scale loss computation.

**********
 Overview
**********

Truncation matrices are sparse transformation matrices that filter
high-frequency components from the input data. This process serves two
main purposes:

#. **Stability Enhancement**: Smoothing the skipped connection data
   helps maintain numerical stability during long autoregressive
   rollouts by reducing noise amplification.

#. **Multi-scale Loss Computation**: For ensemble training, truncation
   matrices can be used to compute losses at different scales.

.. note::

   Truncation matrices can be generated using the ``anemoi-graphs``
   package, or constructed at runtime (on-the-fly mode). For detailed
   instructions on how to create these matrices, see
   :ref:`Create sparse matrices with anemoi-graphs
   <anemoi-graphs:usage-create_sparse_matrices>`.

**********************
 TruncatedConnection
**********************

:class:`anemoi.models.layers.residual.TruncatedConnection` applies a
coarse-graining and reconstruction step to the skip-connection features.
It is configured via a single ``truncation_config`` key that supports
two modes.

**On-the-fly mode** — build the projection graph at startup from a
coarser grid:

.. code:: yaml

   model:
     residual:
       datasets:
         data:   # the dataset key under data.datasets
           _target_: anemoi.models.layers.residual.TruncatedConnection
           truncation_config:
             grid: o32
             num_nearest_neighbours: 3
             sigma: 1.0

**File-based mode** — load pre-computed sparse matrices from disk:

.. code:: yaml

   model:
     residual:
       datasets:
         data:
           _target_: anemoi.models.layers.residual.TruncatedConnection
           truncation_config:
             truncation_down_file_path: /path/to/truncation_down.npz
             truncation_up_file_path: /path/to/truncation_up.npz

.. _multiscale-loss-userguide:

**********************
 Multiscale Loss
**********************

The ``MultiscaleLossWrapper`` implements the multiscale loss formulation
presented in <https://arxiv.org/abs/2506.10868>. It wraps around loss
functions such as the ``CRPS`` loss to provide scale-aware model
training.

The wrapper is configured via a single ``multiscale_config`` key that
supports two modes.

**On-the-fly mode** — build smoothing graphs at startup from a
geometric progression of KNN smoothers:

.. code:: yaml

   training:
     training_loss:
       datasets:
         your_dataset_name:
           _target_: anemoi.training.losses.MultiscaleLossWrapper
           weights: [0.5, 0.25, 0.15, 0.1]
           multiscale_config:
             num_scales: 3          # builds 3 smoothed + 1 full-res = 4 scales
             base_num_nearest_neighbours: 4
             base_sigma: 0.1
             scale_factor: 2
           per_scale_loss:
             _target_: anemoi.training.losses.CRPS
             alpha: 0.95           # 1.0 = fair CRPS, 0.0 = standard, in between = almost fair
             scalers: ['node_weights']

**File-based mode** — load pre-computed sparse matrices from disk:

.. code:: yaml

   training:
     training_loss:
       datasets:
         your_dataset_name:
           _target_: anemoi.training.losses.MultiscaleLossWrapper
           weights: [0.5, 0.25, 0.15, 0.1]
           multiscale_config:
             loss_matrices_path: /path/to/matrices
             loss_matrices:
               - filter_8x.npz   # coarsest scale
               - filter_4x.npz
               - filter_2x.npz
               - null            # full resolution
           per_scale_loss:
             _target_: anemoi.training.losses.CRPS
             alpha: 0.95           # 1.0 = fair CRPS, 0.0 = standard, in between = almost fair
             scalers: ['node_weights']

The loss at each scale is computed on the *residual* between successive
smoothing levels, so that each scale captures the energy in its
frequency band. Scales must be ordered coarsest-first; the final
``null`` entry always applies no smoothing (full resolution).

The number of entries in ``weights`` must equal the total number of
scales (smoothed + full-res).

***************
 Ensemble Size
***************

For ensemble training (``EnsembleTraining``), the number of ensemble
members generated per device is specified in the configuration:

.. code:: yaml

   training:
      ensemble_size_per_device: 4

The number of members per sample also depends on
``num_gpus_per_ensemble`` and ``num_gpus_per_model``; see the note in
:ref:`ensemble-crps-training` for the formula.

*************
 Compilation
*************

PyTorch supports JIT-compilation of code. This can speed up execution
and reduce peak memory usage. For more information, consult `the
introduction to torch.compile
<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>`__
and `the official documentation
<https://docs.pytorch.org/docs/stable/generated/torch.compile.html>`__.

Compilation requires Triton. Normally Triton is pulled in as a
dependency when PyTorch is installed. Otherwise, Triton can be `built
from source
<https://github.com/triton-lang/triton?tab=readme-ov-file#install-from-source>`__
. Compilation requires torch >= 2.6 and torch_geometric >= 2.6. If these
versions are not met, or if Triton is not installed, then anemoi will
run without compilation.

Anemoi exposes 'torch.compile' at the module level through the model
config. Below is an example:

.. code:: yaml

   # config/model/transformer_ens.yaml
   compile:
   - module: anemoi.models.layers.conv.GraphTransformerConv
     options:
       dynamic: false
       mode: max-autotune
   - module: anemoi.models.layers.normalization.ConditionalLayerNorm
     options:
       dynamic: false

Under the 'compile' keyword, you provide a list of modules. These
modules will be marked for compilation when the model is built. During
their first forward pass, these modules will be compiled. No code
modifications are required.

Selected modules can define a training-specific compilation boundary. Graph
score losses use this to compile their local score calculation while keeping
model-parallel communication in eager mode. See :ref:`compiling-graph-scores`
for a configuration example.

You can optionally pass options to torch compile via the 'options'
keyword. A full list of the possible options and their meanings can be
found in the `torch.compile documentation
<https://docs.pytorch.org/docs/stable/generated/torch.compile.html>`__.
