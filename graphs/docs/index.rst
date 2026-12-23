.. _anemoi-graphs:

.. _index-page:

###############
 anemoi-graphs
###############

*anemoi-graphs* builds the graphs on which anemoi models pass
information between locations: where the nodes are, which nodes are
connected, and the features attached to both. You describe a graph in a
YAML *recipe*; anemoi-graphs turns it into a PyTorch Geometric graph
that :ref:`anemoi-models <anemoi-models:index-page>` and
:ref:`anemoi-training <anemoi-training:index-page>` use.

.. graphviz::

   digraph fit {
      rankdir=LR;
      datasets [label="anemoi-datasets\ngrid of each dataset"];
      recipe   [label="recipe.yaml", shape=note];
      graphs   [label="anemoi-graphs", penwidth=2];
      training [label="anemoi-training\nanemoi-models"];
      datasets -> graphs [label="data nodes"];
      recipe -> graphs;
      graphs -> training [label="graph.pt"];
   }

****************
 Where to start
****************

.. list-table::
   :header-rows: 1
   :widths: 35 65

   -  -  If you want to...
      -  Read
   -  -  understand what the graph is for
      -  :ref:`overview`, then :ref:`graphs-introduction`
   -  -  build a first graph
      -  :ref:`installing-graphs` and :ref:`usage-getting_started`
   -  -  train a specific kind of model (regional, stretched,
         hierarchical, several datasets, observations)
      -  :ref:`graphs-recipes`
   -  -  choose or tune nodes, edges and their attributes
      -  :ref:`graphs-node_coordinates`, :ref:`graphs-edges`,
         :ref:`graphs-node_attributes`, :ref:`edge-attributes`
   -  -  add your own node or edge builder
      -  :ref:`graphs-extending`
   -  -  build, check or export graphs in a pipeline
      -  :ref:`cli-introduction`, :ref:`graphs-python-api`,
         :ref:`usage-create_sparse_matrices`

*************
 Quick start
*************

.. code:: console

   $ pip install anemoi-graphs
   $ anemoi-graphs create recipe.yaml graph.pt
   $ anemoi-graphs describe graph.pt

A minimal ``recipe.yaml`` for a global model on an o96 dataset:

.. code:: yaml

   nodes:
     data:
       node_builder:
         _target_: anemoi.graphs.nodes.AnemoiDatasetNodes
         dataset: era5-o96.zarr
     hidden:
       node_builder:
         _target_: anemoi.graphs.nodes.TriNodes
         resolution: 4

   edges:
     - source_name: data      # encoder
       target_name: hidden
       edge_builders:
         - _target_: anemoi.graphs.edges.CutOffEdges
           cutoff_factor: 0.6
     - source_name: hidden    # processor
       target_name: hidden
       edge_builders:
         - _target_: anemoi.graphs.edges.MultiScaleEdges
           x_hops: 1
           scale_resolutions: 4
     - source_name: hidden    # decoder
       target_name: data
       edge_builders:
         - _target_: anemoi.graphs.edges.KNNEdges
           num_nearest_neighbours: 3

:ref:`usage-getting_started` explains each part of it.

*********
 License
*********

*anemoi-graphs* is part of the :ref:`anemoi framework
<anemoi-docs:index>` and is available under the open source `Apache
License`__.

.. __: http://www.apache.org/licenses/LICENSE-2.0.html

..
   ..................................................................................

..
   From here defines the TOC in the sidebar, but is not rendered directly on the page.

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Get started

   installing
   usage/getting_started

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Concepts

   overview
   graphs/introduction

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Recipes

   recipes/index

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Building blocks

   graphs/node_coordinates
   graphs/node_attributes
   graphs/edges
   graphs/edge_attributes
   graphs/post_processor

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Extending

   extending/index

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Operating

   cli/introduction
   operating/python_api
   usage/create_sparse_matrices

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: API reference

   modules/schemas
   modules/node_builder
   modules/edge_builder
   modules/node_attributes
   modules/edge_attributes
   modules/graph_creator
   modules/graph_inspector
   modules/post_processor

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Contributing

   contributing
