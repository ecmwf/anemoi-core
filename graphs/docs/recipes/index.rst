.. _graphs-recipes:

#########
 Recipes
#########

Each recipe is a complete graph for one kind of model. Start from the
one closest to your use case and change it, rather than writing a
recipe from scratch.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   -  -  I want to train...
      -  Recipe
      -  anemoi-training preset (``graph=``)

   -  -  a global model on one gridded dataset
      -  :ref:`usage-getting_started`
      -  ``multi_scale`` (default), ``encoder_decoder_only``

   -  -  a regional model with a global boundary
      -  :ref:`usage-limited_area`
      -  ``limited_area``

   -  -  a global model with higher resolution over one region
      -  :ref:`graphs-recipe-stretched`
      -  ``stretched_grid``

   -  -  a model with several latent resolutions (U-Net-like)
      -  :ref:`graphs-recipe-hierarchical`
      -  ``hierarchical_2level``, ``hierarchical_3level``,
         ``hierarchical_2level_encoder_decoder_only``

   -  -  a model on several datasets at once
      -  :ref:`graphs-recipe-multi-dataset`
      -  ``multi``, ``multidomain``, ``downscaling``

   -  -  a model that ingests observations
      -  :ref:`graphs-recipe-observations`
      -  —

   -  -  a model without message passing between grid points
      -  a single node set, no edges (see ``point_wise``)
      -  ``point_wise``

   -  -  a model on a graph built beforehand
      -  ``anemoi-graphs create`` once, then point training at the file
      -  ``existing``

The presets live in ``anemoi/training/config/graph/`` in
anemoi-training. They use Hydra interpolations (``${...}``) to take the
dataset from the dataloader config; the recipes in this section spell
the values out, so that they can be built on their own with
``anemoi-graphs create``.

.. note::

   As in every recipe, the data nodes are built with
   ``AnemoiDatasetNodes``. To build and inspect a recipe without the
   data, see :ref:`graphs-node_coordinates`.

.. toctree::
   :maxdepth: 1
   :hidden:

   ../usage/limited_area
   stretched_grid
   hierarchical
   multi_dataset
   observations
