.. _modules-edge_builder:

##############
 Edge builder
##############

An edge builder creates the edges between two sets of nodes: it combines
the connections computed by one or more edge connection builders and
then computes the edge attributes on them.

.. autoclass:: anemoi.graphs.edges.EdgeBuilder
   :members:
   :no-undoc-members:

**************************
 Edge connection builders
**************************

Edge connection builders only compute the connections (the
``edge_index``) between two sets of nodes.

.. automodule:: anemoi.graphs.edges.builders.euclidean.cutoff
   :members:
   :exclude-members: BaseCutOffEdges
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.graphs.edges.builders.euclidean.knn
   :members:
   :exclude-members: BaseKNNEdges
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.graphs.edges.builders.multi_scale
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.graphs.edges.builders.healpix
   :members:
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.graphs.edges.builders.icon
   :members:
   :exclude-members: BaseICONEdgeBuilder
   :no-undoc-members:
   :show-inheritance:

.. automodule:: anemoi.graphs.edges.builders.delaunay
   :members:
   :no-undoc-members:
   :show-inheritance:
