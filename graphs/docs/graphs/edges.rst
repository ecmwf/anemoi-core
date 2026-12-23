.. _graphs-edges:

#####################
 Edges - Connections
#####################

Once the `nodes`, :math:`V`, are defined, you can create the `edges`,
:math:`E`, that will connect them. These connections are listed in the
``edges`` section of the recipe file, and they are created independently
for each (`source name`, `target name`) pair specified.

Each entry of the ``edges`` section is an **edge builder**
(:class:`~anemoi.graphs.edges.EdgeBuilder`), which creates the edges
between one pair of node sets in two steps:

#. Its **edge connection builders**, listed in ``edge_builders``,
   compute the connections (the ``edge_index``) between the source and
   target nodes.

#. The edge attributes, listed in ``attributes``, are computed on those
   connections. See the :ref:`attributes <edge-attributes>` page for
   more details.

.. code:: yaml

   edges:
     - source_name: data
       target_name: hidden
       edge_builders:
       - _target_: anemoi.graphs.edges.CutOffEdges
         cutoff_factor: 0.7

If ``edge_builders`` lists more than one edge connection builder, their
connections are combined, and the edge attributes are computed once on
the combined edges. Each edge connection builder can use a different
method and different source/target masks. For example, to connect the
data and hidden nodes with a cut-off radius, and add nearest-neighbour
connections from the data nodes in a limited area (marked by the
``cutout`` node attribute):

.. code:: yaml

   edges:
     - source_name: data
       target_name: hidden
       edge_builders:
       - _target_: anemoi.graphs.edges.CutOffEdges
         cutoff_factor: 0.7
       - _target_: anemoi.graphs.edges.KNNEdges
         num_nearest_neighbours: 3
         source_mask_attr_name: cutout
       attributes:
         edge_length:
           _target_: anemoi.graphs.edges.attributes.EdgeLength

********************
 Choosing a method
********************

The methods differ in what they guarantee when the density of the
source nodes changes, as at the border of a stretched or limited-area
grid:

.. figure:: ../_static/figures/edge_methods.svg
   :alt: KNNEdges, CutOffEdges and ReversedKNNEdges on the same nodes
   :align: center

   The same source nodes, four times denser east of the dashed line,
   connected to the same target nodes by three methods (drawn by
   ``docs/_scripts/make_figures.py``).

-  ``KNNEdges`` gives every target node the same number of edges, but
   in dense areas some source nodes are connected to no target: their
   information never reaches the hidden nodes.
-  ``CutOffEdges`` connects every source node within the radius, so the
   number of edges per target node grows with the source density.
-  ``ReversedKNNEdges`` connects every source node to its nearest target
   nodes, so no source node is left out, with fewer edges than a cut-off
   radius large enough to cover all of them.

For an encoder, every data node should reach the hidden nodes, which
rules out ``KNNEdges`` when the data nodes are denser than the hidden
nodes. For a decoder, ``KNNEdges`` gives every data node the same
number of hidden nodes to read from.

Below are the available methods for defining the edge connections:

.. toctree::
   :maxdepth: 1

   edges/cutoff
   edges/knn
   edges/multi_scale
   edges/delaunay

Additionally, there are 2 extra arguments (``source_mask_attr_name`` and
``target_mask_attr_name``) that can be used in the edge configuration to
mask source and/or target nodes. This can be useful to different use
cases, such as Limited Area Modeling (LAM) where your decoder edges
should only connect to the nodes in the limited area.

.. code:: yaml

   edges:
     - source_name: hidden
       target_name: data
       edge_builders:
       - _target_: anemoi.graphs.edges.KNNEdges
         num_nearest_neighbours: 5
         target_mask_attr_name: cutout
