###############################
 From XArray Compatible Source
###############################

To define the `node coordinates` based on a XArray file, you can use the
following YAML configuration:

.. code:: yaml

   nodes:
     hidden: # name of the nodes
       node_builder:
         _target_: anemoi.graphs.nodes.XArrayNodes
         dataset: /path/to/xarray/compatible/source.zarr
         lat_key: latitudes
         lon_key: longitudes

where `dataset` is the path to the xarray compatible file and `lat_key`
and `lon_key` are optional arguments (defaults: ``lat`` and ``lon``)
with the key names of the latitude and longitude arrays.

.. note::

   To enable reading from XArray compatible sources you must install
   xarray or the “xarray” extras:

   .. code:: bash

      pip install anemoi-graphs[xarray]
