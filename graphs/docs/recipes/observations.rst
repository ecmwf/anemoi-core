.. _graphs-recipe-observations:

########################
 Ingesting observations
########################

Observations are tabular data: the reports of a station or a satellite
change position from one sample to the next, and every sample has a
different number of them. Their nodes are therefore placed from each
data sample, not once from a node builder, and the edges that touch
them are built by the model for every batch.

You still describe them in the same recipe. When anemoi-training builds
the model, it splits the recipe in two:

-  **static part**: the node sets of gridded datasets and of the hidden
   mesh, and the edges between them. They are built once, with
   anemoi-graphs, and saved to ``system.input.graph``.
-  **dynamic part**: the node sets of tabular datasets, and every edge
   with a tabular dataset at one end. Their edge builders and
   attributes are kept, and applied by the model to the positions of
   each batch.

.. graphviz::

   digraph obs {
      rankdir=LR;
      subgraph cluster_in {
         label="rebuilt for every batch"; style="rounded,dashed"; color="#c0504d";
         obs_in [label="observations\n(positions from the batch)"];
      }
      subgraph cluster_static {
         label="built once, stored in the graph file"; style="rounded,dashed"; color="#4a78a8";
         era5_in [label="era5 (gridded)"];
         hidden [label="hidden"];
         era5_out [label="era5"];
         era5_in -> hidden;
         hidden -> hidden;
         hidden -> era5_out;
      }
      subgraph cluster_out {
         label="rebuilt for every batch"; style="rounded,dashed"; color="#c0504d";
         obs_out [label="observations"];
      }
      obs_in -> hidden [label="ReversedKNN\n+ timedeltas", color="#c0504d"];
      hidden -> obs_out [label="KNN\n+ timedeltas", color="#c0504d"];
   }

********
 Recipe
********

.. literalinclude:: yaml/observations.yaml
   :language: yaml

*******************
 What is different
*******************

The observation nodes are placed from the sample
   Like every data node set, the observations are declared with
   ``AnemoiDatasetNodes`` on their dataset, so that the recipe names the
   dataset each node set stands for. For a tabular dataset, the model
   places the nodes at the positions of the reports in each sample;
   the ``attributes`` of the node set are computed on those nodes.

The encoder starts from the observations
   ``ReversedKNNEdges`` searches from the source nodes: each
   observation is connected to its nearest hidden node, so that no
   report is dropped however the reports are spread. ``KNNEdges`` in
   the encoder would instead connect each hidden node to its nearest
   reports, and leave out the reports in dense areas.

Time is a feature
   The reports of one sample are spread over a time window.
   ``Timedeltas`` gives each report its offset from the sample's
   reference date, as a node attribute (see
   :ref:`graphs-node-attributes-timedeltas`) or as an edge attribute
   (see :ref:`edge-attributes`). The edge attribute must say which end
   holds the observations: ``node_axis: source`` in the encoder,
   ``node_axis: target`` in the decoder.

Build it from anemoi-training
   anemoi-training knows which datasets are tabular and splits the
   recipe as above. ``anemoi-graphs create`` does not: it would treat
   every node set as static. To build or inspect the static part with
   the command line, keep it in a recipe of its own.

.. seealso::

   The segmented nearest-neighbour search for changing point sets in
   :doc:`../graphs/edges/knn`.
