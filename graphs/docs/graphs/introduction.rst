.. _graphs-introduction:

#####################
 Anatomy of a recipe
#####################

A recipe is a YAML file with up to three sections. Each one becomes a
part of the graph:

.. graphviz::

   digraph anatomy {
      rankdir=LR;
      recipe [shape=Mrecord, label="recipe.yaml|<n> nodes:\l  name: node_builder, attributes\l|<e> edges:\l  - source_name, target_name,\l    edge_builders, attributes\l|<p> post_processors:\l  - ...\l"];
      subgraph cluster_graph {
         label="graph.pt (HeteroData)"; style="rounded,dashed"; color="#c0504d";
         g_nodes [label="graph[name]\nx (coordinates), attributes"];
         g_edges [label="graph[(source, 'to', target)]\nedge_index, attributes"];
      }
      recipe:n -> g_nodes;
      recipe:e -> g_edges;
      recipe:p -> g_nodes [style=dashed, label="change"];
      recipe:p -> g_edges [style=dashed];
   }

This page describes each section. Which node sets and edge sets an
encoder-processor-decoder model needs is explained in
:ref:`overview`; complete recipes are in :ref:`graphs-recipes`.

*******
 Nodes
*******

The `nodes` are defined in the ``nodes`` section of the recipe file. The
keys are the names of the sets of `nodes` that will later be used to
build the connections. Each `nodes` configuration must include a
``node_builder`` section describing how to define the `nodes`, and can
optionally include node `attributes`.

A simple example of the nodes definition, for two sets of nodes, looks
like this:

.. literalinclude:: ../usage/yaml/nodes.yaml
   :language: yaml

In this example, two sets of nodes are defined, which have been named
``data`` and ``hidden`` (these names are later used to define edges).
The ``data`` nodes have been defined based on coordinates specified in a
:ref:`anemoi dataset <anemoi-file>` and the hidden nodes are specified based on
a :ref:`triangular refined icosahedron <trinodes>` algorithm.

Several methods are currently supported to create your nodes. You can
use indistinctly any of these to create your `data` or `hidden` nodes:

-  :doc:`node_coordinates/anemoi_dataset`
-  :doc:`node_coordinates/npz_file`
-  :doc:`node_coordinates/xarray_file`
-  :doc:`node_coordinates/reduced_gaussian`
-  :doc:`node_coordinates/icon_mesh`
-  :doc:`node_coordinates/text_file`
-  :doc:`node_coordinates/latlon_arrays`
-  :doc:`node_coordinates/tri_refined_icosahedron`
-  :doc:`node_coordinates/hex_refined_icosahedron`
-  :doc:`node_coordinates/healpix`
-  :doc:`node_coordinates/kmeans_clusters`

In addition to the ``node_builder`` section, the `nodes` configuration
can contain an optional section to define additional node attributes
(weights, mask, ...). For example, the weights can be used to define the
importance of each node in the loss function, or the masks can be used
to build connections only between subsets of nodes. See the
:ref:`attributes <graphs-node_attributes>` page for more details.

*******
 Edges
*******

The ``edges`` section in the recipe file defines the edges between the
nodes through which information will flow. These connections are defined
between pairs of `nodes` sets (source and target, specified by
`source_name` and `target_name`). Each entry is an edge builder, which
lists in ``edge_builders`` one or more edge connection builders that
compute the connections. There are several methods to build these
connections, including cutoff (`CutOffEdges`) or nearest neighbours
(`KNNEdges`). See the :ref:`edges <graphs-edges>` page for more details.

An ``edges`` entry may list several edge builders: their edges are
merged into one edge set, and the attributes are computed once on the
merged set. This is how a limited-area graph combines the edges of the
region with the edges of its boundary (see :ref:`usage-limited_area`).

Available methods for defining edges are:

-  :ref:`Cut-off radius <cutoff_radius>` (``CutOffEdges``,
   ``ReversedCutOffEdges``)
-  :ref:`K-nearest neighbours <knn>` (``KNNEdges``, ``ReversedKNNEdges``,
   ``MutualKNNEdges``)
-  :ref:`Multi-scale connections <multi_scale>` (``MultiScaleEdges``,
   ``HEALPixMultiScaleEdges``)
-  :ref:`Spherical Delaunay triangulation <delaunay>`
   (``SphericalDelaunayEdges``)
-  :doc:`ICON topology <node_coordinates/icon_mesh>`
   (``ICONTopologicalEncoderEdges``, ``ICONTopologicalProcessorEdges``,
   ``ICONTopologicalDecoderEdges``)

As with the nodes, the edges can have additional attributes - see the
:ref:`attributes <edge-attributes>` page for more details.

*****************
 Post-processors
*****************

The optional ``post_processors`` section lists steps that run after all
nodes and edges are built, for example to remove the nodes that no edge
reaches, or to sort the edges. See :ref:`graphs-post_processor`.
