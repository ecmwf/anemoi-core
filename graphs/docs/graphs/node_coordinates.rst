.. _graphs-node_coordinates:

#####################
 Nodes - Coordinates
#####################

The `nodes` are defined in the ``nodes`` section of the recipe file. The
keys are the names of the sets of `nodes` that will later be used to
build the connections. Each `nodes` configuration must include a
``node_builder`` section describing how to define the `nodes`.

.. important::

   **Data nodes are always built with** ``AnemoiDatasetNodes``, for
   gridded and tabular datasets alike, so that they match the dataset
   the model is trained on, including any ``cutout``, ``thinning`` or
   other anemoi-datasets operation. The other builders below are for the
   hidden nodes.

   To try a recipe without the data, a builder can stand in for a
   dataset on the same grid, for example ``ReducedGaussianGridNodes``
   with ``grid: o96`` for an o96 dataset. Switch back to
   ``AnemoiDatasetNodes`` for training.

   The one exception is ICON: the ICON topological edges require
   ``ICONCellGridNodes`` as data nodes (see
   :doc:`node_coordinates/icon_mesh`).

The `nodes` can be defined based on the coordinates already available in
a file using the following methods:

.. toctree::
   :maxdepth: 1

   node_coordinates/anemoi_dataset
   node_coordinates/npz_file
   node_coordinates/xarray_file
   node_coordinates/reduced_gaussian
   node_coordinates/icon_mesh
   node_coordinates/text_file
   node_coordinates/latlon_arrays

Alternatively, nodes can be designed based on other algorithms. A common
approach is to project an icosahedron onto the earth's surface, and
refine it iteratively to reach the desired resolution. Currently
available methods of this kind are:

.. toctree::
   :maxdepth: 1

   node_coordinates/tri_refined_icosahedron
   node_coordinates/hex_refined_icosahedron
   node_coordinates/healpix

For domains that are irregular or only cover part of the globe, the
nodes can instead be placed so that they follow the shape of the area of
interest:

.. toctree::
   :maxdepth: 1

   node_coordinates/kmeans_clusters
