.. _anemoi-file:

#####################
 From anemoi dataset
#####################

This class builds a set of nodes from a anemoi dataset. The nodes are
defined by the coordinates of the dataset. The `AnemoiDatasetNodes`
class supports operations compatible with :ref:`anemoi-datasets
<anemoi-datasets:index-page>`.

To define the `node coordinates` based on a anemoi dataset, you can use
the following YAML configuration:

.. code:: yaml

   nodes:
     data: # name of the nodes
       node_builder:
         _target_: anemoi.graphs.nodes.AnemoiDatasetNodes
         dataset: /path/to/dataset.zarr
       attributes: ...

where `dataset` is the path to the anemoi dataset.

The ``AnemoiDatasetNodes`` class supports operations over multiple
datasets. For example, the :doc:`cutout <anemoi-datasets:using/combining>`
operation supports combining a regional dataset and a global dataset to
enable both limited area and stretched grids. To define the `node coordinates`
that combine multiple anemoi datasets, you can use the following YAML
configuration:

.. code:: yaml

   nodes:
     data:  # name of the nodes
       node_builder:
         _target_: anemoi.graphs.nodes.AnemoiDatasetNodes
         dataset:
           cutout:
           - dataset: /path/to/lam_dataset.zarr
             thinning: 25 # sample every n-th point (only for lam_dataset), optional
           - dataset: /path/to/boundary_forcing.zarr
           min_distance_km: 10
           max_distance_km: null
       attributes: ...

.. note::
    The parameter `max_distance_km` is typically used in Limited Area Models (LAMs) to avoid
    loading (global) grid points that are far from the area of interest, which helps reduce
    memory usage.
