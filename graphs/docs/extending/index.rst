.. _graphs-extending:

######################
 Write your own parts
######################

A recipe only names Python classes: every ``_target_`` is imported and
called with the arguments next to it. To add a new way of placing
nodes, connecting them or describing them, write a class that derives
from the right base class, and name it in the recipe. You do not need
to change anemoi-graphs.

.. graphviz::

   digraph extend {
      rankdir=TB;
      recipe [label="recipe.yaml\n_target_: my_graphs.RegularLatLonNodes", shape=note];
      subgraph cluster_steps {
         label="GraphCreator.create_graph(), in this order"; style="rounded,dashed"; color="#4a78a8";
         nodes [label="1. node builders\nget_coordinates()"];
         nattr [label="2. node attributes\n_get_raw_values()"];
         edges [label="3. edge builders\ncompute_edge_index()"];
         eattr [label="4. edge attributes\n_compute_edge_attribute()"];
         post  [label="5. post-processors\nupdate_graph()"];
         nodes -> nattr -> edges -> eattr -> post;
      }
      recipe -> nodes;
   }

The method in each box is the one a new class has to implement. The
examples below are in one module, ``my_graphs.py``, which must be
importable (installed, or on ``PYTHONPATH``).

**************
 Node builder
**************

Derive from ``BaseNodeBuilder`` and return the coordinates from
``get_coordinates``, as a ``(num_nodes, 2)`` tensor of latitudes and
longitudes in **radians**. ``reshape_coords`` converts arrays in
degrees.

.. literalinclude:: example/my_graphs.py
   :language: python
   :pyobject: RegularLatLonNodes

The ``name`` and ``attributes`` arguments are filled in from the
recipe: ``name`` is the key of the node set.

****************
 Node attribute
****************

Derive from ``BaseNodeAttribute`` and return one value per node from
``_get_raw_values``. The base class adds the feature dimension and
applies ``norm``. The coordinates are in ``nodes.x``, and the
attributes computed before this one are available too.

.. literalinclude:: example/my_graphs.py
   :language: python
   :pyobject: AbsLatitude

**************
 Edge builder
**************

Derive from ``BaseEdgeConnectionBuilder`` and return the
``(2, num_edges)`` edge index, source indices first. For a method based
on distances, derive from ``BaseDistanceEdgeConnectionBuilder`` instead
and reuse the node masks and search back ends of ``KNNEdges`` and
``CutOffEdges``. ``KNNEdges`` in
``anemoi/graphs/edges/builders/euclidean/knn.py`` is a short example to
start from.

****************
 Edge attribute
****************

Derive from ``BaseEdgeAttributeBuilder``, set ``node_attr_name`` to the
node attribute you need (``x`` for the coordinates), and compute one
value per edge in ``_compute_edge_attribute``. ``x_i`` holds the target
nodes of the edges and ``x_j`` the source nodes, following the
PyTorch Geometric convention.

.. literalinclude:: example/my_graphs.py
   :language: python
   :pyobject: LatitudeDifference

****************
 Post-processor
****************

Derive from ``PostProcessor`` and change the graph in place in
``update_graph``. Post-processors run last, after the nodes and edges
of the whole recipe exist.

.. literalinclude:: example/my_graphs.py
   :language: python
   :pyobject: DropEdgeAttributes

*******************
 Use them together
*******************

.. literalinclude:: example/recipe.yaml
   :language: yaml

.. code:: console

   $ PYTHONPATH=. python -c "from anemoi.graphs.create import GraphCreator; GraphCreator.initialize_from_config('recipe.yaml').create_graph('graph.pt')"

***************************************
 Using your classes in anemoi-training
***************************************

anemoi-training validates the graph config against the schemas in
``anemoi/graphs/schemas/``, which list every class of anemoi-graphs by
its ``_target_``. A class of your own is not in them, so either:

-  turn validation off with ``config_validation: False``; or
-  contribute the class to anemoi-graphs, see below.

**************************************
 Contributing a part to anemoi-graphs
**************************************

A part that others can use belongs in anemoi-graphs. In addition to the
class itself:

#. Export it from the ``__init__.py`` of its sub-package (for example
   ``anemoi/graphs/nodes/__init__.py``), so that the ``_target_`` is
   short and stable.
#. Add a schema for its arguments in ``anemoi/graphs/schemas/``, and
   add it to the union of its kind (``NodeBuilderSchemas``,
   ``EdgeBuilderSchemas``, ``NodeAttributeSchemas``,
   ``EdgeAttributeSchema`` or ``ProcessorSchemas``).
#. Add unit tests next to the existing ones in ``graphs/tests/``.
#. Document it on the page of its kind in the
   :ref:`user guide <graphs-introduction>`, and add it to the API
   reference in ``docs/modules/``.

See :ref:`dev-contributing` for the development set-up.
