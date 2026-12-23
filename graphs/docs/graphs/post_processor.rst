.. _graphs-post_processor:

#################
 Post-processors
#################

The anemoi-graphs package provides an API to implement post-processors,
which are optional methods applied after a graph is constructed. These
post-processors allow users to modify or refine the graph to suit
specific use cases. They can be configured in the recipe file to enable
flexible and automated post-processing workflows.

************************
 RemoveUnconnectedNodes
************************

The ``RemoveUnconnectedNodes`` post-processor is designed to prune
unconnected nodes from a graph. This is particularly useful in scenarios
where disconnected nodes do not contribute to the analysis or where the
focus is limited to a specific subset of the graph.

One notable application of ``RemoveUnconnectedNodes`` is in Limited Area
Modeling (LAM), where a global dataset is often specified as a forcing
boundary, but the analysis is only concerned with nodes near the limited
area boundary. By pruning unconnected nodes, this post-processor ensures
the resulting graph is focused on the region of interest, making it more
efficient during training.

The ``RemoveUnconnectedNodes`` post-processor also provides
functionality to store the indices of the pruned nodes (mask). This
feature is particularly valuable for workflows involving training or
inference, as it enables users to repeat the same masking operation
consistently across different stages of analysis. To enable this
feature, the user can specify the ``save_mask_indices_to_attr`` parameter.
This parameter takes a string that represents the name of the new node
attribute where the masking indices will be stored.

.. code:: yaml

   nodes: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveUnconnectedNodes
     nodes_name: data
     save_mask_indices_to_attr: indices_connected_nodes # optional

The ``RemoveUnconnectedNodes`` post-processor also supports an
``ignore`` argument, which is optional but highly convenient in certain
use cases. This argument corresponds to the name of a node attribute
used as a mask to prevent certain nodes from being dropped, even if they
are unconnected. For example, in LAM workflows, it may be necessary to
retain data nodes from the regional dataset that remain unconnected.

By specifying the ignore argument, users can ensure that such nodes are
preserved. For example:

.. code:: yaml

   nodes: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveUnconnectedNodes
     nodes_name: data
     ignore: important_nodes
     save_mask_indices_to_attr: indices_connected_nodes # optional

In this configuration, any node with the attribute `important_nodes` set
will not be pruned, regardless of its connectivity status.

*******************
 SubsetNodesInArea
*******************

The ``SubsetNodesInArea`` post-processor is used to focus the graph on a
specific geographic region. It removes all nodes that fall outside the
user-defined area, as well as any edges connected to those nodes. This
is useful for restricting analysis or training to a particular spatial
domain, ensuring that only relevant nodes and their relationships are
retained in the graph.

.. code:: yaml

   nodes: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.SubsetNodesInArea
     nodes_name: [data, hidden]
     area: [40, 10, 20, 30] # (north, west, south, east)
     save_mask_indices_to_attr: indices_in_area # optional

The area is defined by four values representing the northern, western,
southern, and eastern boundaries, in that order: `(north, west, south,
east)`. Only nodes within these boundaries will be retained in the
graph.

********************
 RestrictEdgeLength
********************

The ``RestrictEdgeLength`` post-processor will remove edges longer than
a certain threshold (set in km). This can be useful when one or multiple
edge connection builders create edges of various lengths, some of which are
undesirable. For example when using ``KNNEdges`` applied to all of the
hidden mesh but only a subset of the data nodes (e.g. those in a LAM
region) also connections are made to hidden mesh nodes very far away
from the restricted set of data nodes. With this post-processor one can
remove such edges, effectively providing a ``KNNedges`` algorithm
applied only that part of the data mesh within a certain distance to the
restricted set of data nodes.

After the long edges are removed the edge attributes are recomputed,
since the removal of a large number of edges can change their
distribution.

.. code:: yaml

   nodes: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RestrictEdgeLength
     source_name: data                #source nodes of the edges to be processed
     target_name: hidden              #target nodes of the edges to be processed
     max_length_km: 20                #edges longer than the threshold of 20 km will be removed

The ``RestrictEdgeLength`` post-processor also supports the
``source_mask_attr_name`` and ``target_mask_attr_name`` arguments. These
are optional but allow to refer to a Boolean attribute of the
source/target nodes and only those edges whose source/target is ``True``
under this Boolean mask will be postprocessed. This can be useful if one
wants to exclude a subset of edges that are allowed to be longer than
the threshold. An example usage:

.. code:: yaml

   nodes:
     data:
       node_builder: ...
       attributes:
         cutout:
           _target_: anemoi.graphs.nodes.attributes.CutOutMask
     hidden: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RestrictEdgeLength
     source_name: data                #source nodes of the edges to be processed
     target_name: hidden              #target nodes of the edges to be processed
     max_length_km: 20                #edges longer than this threshold (in km) will be removed
     source_mask_attr_name: cutout    #optional

With this configuration only edges whose source is in the cutout region
will be post-processed, i.e. those edges with source node outside the
cutout region will be preserved regardless of their length.

*****************
 RemoveSelfEdges
*****************

The ``RemoveSelfEdges`` post-processor removes self edges from an edge
store after the graph has been constructed.

.. code:: yaml

   nodes: ...
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveSelfEdges
     source_name: hidden
     target_name: hidden

This processor applies to edge stores where ``source_name`` and
``target_name`` refer to the same node set. After self edges are
removed, edge attributes for that edge store are recomputed.

************************************
 Edge Index Sorting Post-processors
************************************

The anemoi-graphs package provides two post-processors for sorting edge
indices: ``SortEdgeIndexBySourceNodes`` and
``SortEdgeIndexByTargetNodes``. These processors help organize the edge
indices in a consistent order, which can be useful for deterministic
behavior and improved performance in certain operations.

SortEdgeIndexBySourceNodes
==========================

This post-processor sorts all edge indices based on the source nodes. It
can be configured to sort in either ascending or descending order:

.. code:: yaml

   post_processors:
   - _target_: anemoi.graphs.processors.SortEdgeIndexBySourceNodes
     descending: True  # optional, defaults to true

SortEdgeIndexByTargetNodes
==========================

Similar to the source node sorter, this post-processor sorts edge
indices based on the target nodes:

.. code:: yaml

   post_processors:
   - _target_: anemoi.graphs.processors.SortEdgeIndexByTargetNodes
     descending: True  # optional, defaults to true

Both processors maintain the consistency of all edge attributes while
sorting, ensuring that the relationship between edge indices and their
corresponding attributes remains intact.

**************************************
 RemoveEdgesCrossingArea
**************************************

The ``RemoveEdgesCrossingArea`` post-processor removes the edges that
cross a given area. The area is defined by a boolean attribute of a
reference set of nodes, where ``True`` marks the points inside the
restricted area.

This is useful for domains that are physically disconnected, such as the
ocean, where an edge builder with no knowledge of the land/sea boundary
connects nodes that should not exchange information. A typical example
is ``SphericalDelaunayEdges`` applied to an ocean mesh, which connects basins
across narrow land barriers.

In the example below, the data nodes come from an ocean dataset, where
the ``sst`` variable is missing over land. ``sea_mask`` is therefore
``True`` over the sea, and ``land_mask``, its negation, is ``True`` over
land:

.. code:: yaml

   nodes:
     data:
       node_builder:
         _target_: anemoi.graphs.nodes.AnemoiDatasetNodes
         dataset: /path/to/ocean-dataset.zarr
       attributes:
         sea_mask:
           _target_: anemoi.graphs.nodes.attributes.NonmissingAnemoiDatasetVariable
           variable: sst
         land_mask:
           _target_: anemoi.graphs.nodes.attributes.BooleanNot
           masks: sea_mask
   edges: ...

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveEdgesCrossingArea
     source_name: hidden
     target_name: hidden
     reference_nodes_name: data        # nodes holding the mask
     reference_attribute_name: land_mask  # True inside the restricted area
     num_middle_points: 1              # optional

Each edge is checked by sampling ``num_middle_points`` points evenly
spaced along the great circle between its nodes, and looking up the
closest node of the reference set. If any of those points is closest
to a node inside the restricted area, the edge is removed. The default,
``num_middle_points: 1``, tests only the midpoint of the edge; a larger
value makes the test stricter at the cost of a slower post-processing
step.

.. note::

   The test is based on the nearest reference node, so its resolution is
   limited by the resolution of the reference grid. Narrow barriers may
   be missed if the reference nodes are too coarse to resolve them.

.. note::

   An edge between two (nearly) antipodal nodes has no unique great
   circle, so the points along it are undefined. Such edges span half
   the globe and are always removed, with a warning.

This post-processor also supports the ``source_mask_attr_name`` and
``target_mask_attr_name`` arguments, which restrict the check to the
edges whose source and/or target node is ``True`` under the given
boolean attribute. The remaining edges are preserved regardless of
whether they cross the area.

*************************
 RemoveEdgesOutsideArea
*************************

The ``RemoveEdgesOutsideArea`` post-processor is the complement of
``RemoveEdgesCrossingArea``: it removes the edges that leave the area
defined by the reference attribute, i.e. the edges that are sampled at a
point whose closest reference node is ``False`` under the attribute.

It takes the same arguments, and is a convenience for the case where the
available mask describes the area of interest rather than the area to
avoid. With the ``sea_mask`` and ``land_mask`` attributes defined above,
which are complementary, the two configurations below are equivalent:

.. code:: yaml

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveEdgesOutsideArea
     source_name: hidden
     target_name: hidden
     reference_nodes_name: data
     reference_attribute_name: sea_mask

.. code:: yaml

   post_processors:
   - _target_: anemoi.graphs.processors.RemoveEdgesCrossingArea
     source_name: hidden
     target_name: hidden
     reference_nodes_name: data
     reference_attribute_name: land_mask
