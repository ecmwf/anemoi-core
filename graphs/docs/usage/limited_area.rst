.. _usage-limited_area:

#############################
 Limited Area Modeling (LAM)
#############################

Anemoi Graphs brings another level of flexibility to the user by
allowing the definition of limited area graphs.

*****************************************
 Define hidden nodes in area of interest
*****************************************

The user can use a regional dataset to define the `data` nodes over the
region of interest. Then, it can define the hidden nodes only over the
region of interest using any of the ``LimitedArea_____Nodes`` classes.

.. literalinclude:: yaml/lam_nodes_wo_boundary.yaml
   :language: yaml

************************************************
 Cut out regional dataset into a global dataset
************************************************

In this case, the user may want to include boundary forcings to the
region of interest. AnemoI Graphs allows the user to use two datasets to
build the `data` nodes, combining nodes from the LAM dataset and the
global dataset (as boundary forcings). The class ``AnemoiDatasetNodes``
allows this functionality:

.. literalinclude:: yaml/cutout_zarr.yaml
   :language: yaml

The ``AnemoiDatasetNodes`` supports an optional ``thinning`` argument
which can be used to sampling points from the regional dataset to reduce
computation during development stage. In addition, the ``max_distance_km``
arguments can be used to avoid loading (global) grid points that are far
from the area of interest, which helps reduce memory usage. To this aim,
you want to specify a value for ``max_distance_km`` that is large enough
to include all the boundary nodes connected. You should consider at least
the ``margin_radius_km`` (from the ``LimitedAreaTriNodes``) and the
connectivity of your encoding edges.

In addition, the ``CutOutMask`` node attribute (``cutout_mask`` in the
example above) stores a mask showing which nodes come from the regional
dataset (``True``) and which from the global dataset (``False``).

.. code:: console

   >>> graph
   HeteroData(
      data={
         x=[40320, 2],
         node_type='AnemoiDatasetNodes',
         area_weight=[40320, 1],
         cutout_mask=[40320, 1],
      }
   )

*********************************************
 Define hidden nodes over region of interest
*********************************************

Once the `data` nodes are defined, the user can define the hidden nodes
only over the region of interest. In this case, the area of interest is
defined by the `data` nodes masked by the ``cutout`` attribute.

.. literalinclude:: yaml/limited_area_nodes.yaml
   :language: yaml

.. code:: console

   >>> graph
   HeteroData(
      data={
         x=[40320, 2],
         node_type='AnemoiDatasetNodes',
         area_weight=[40320, 1],
         cutout_mask=[40320, 1],
      },
      hidden={
         x=[10242, 2],
         node_type='TriNodes',
      }
   )

**************
 Adding edges
**************

The user may define the edges using the same configuration as for the
global graphs. Optionally, the ``target_mask_attr_name`` argument of the
decoder edge builder restricts the decoder connections to the data
nodes of the regional dataset:

.. code:: yaml

   nodes: ...

   edges:
     # A) Encoder connections
     - source_name: data
       target_name: hidden
       edge_builders:
       - _target_: anemoi.graphs.edges.CutOffEdges
         cutoff_factor: 0.7
     # B) Decoder connections
     - source_name: hidden
       target_name: data
       edge_builders:
       - _target_: anemoi.graphs.edges.KNNEdges
         num_nearest_neighbours: 3
         target_mask_attr_name: cutout_mask
     # C) Processor connections
     - source_name: hidden
       target_name: hidden
       edge_builders:
       - _target_: anemoi.graphs.edges.MultiScaleEdges
         x_hops: 1
