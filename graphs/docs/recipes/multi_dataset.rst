.. _graphs-recipe-multi-dataset:

#############################
 Several datasets, one model
#############################

anemoi-training can train one model on several datasets at once, for
example an atmospheric reanalysis and a land-surface dataset on
different grids. The graph gives each dataset its own node set, its own
encoder and its own decoder, and all of them share the hidden nodes.

.. graphviz::

   digraph multi {
      rankdir=LR;
      era5   [label="era5 (o96)"];
      land   [label="land (o48)"];
      hidden [label="hidden\n(shared)"];
      era5_out [label="era5"];
      land_out [label="land"];
      era5 -> hidden [label="encoder"];
      land -> hidden [label="encoder"];
      hidden -> hidden [label="processor"];
      hidden -> era5_out [label="decoder"];
      hidden -> land_out [label="decoder"];
   }

********
 Recipe
********

.. literalinclude:: yaml/multi_dataset.yaml
   :language: yaml

***************
 What to check
***************

Node names
   The model looks up the nodes of each dataset by the dataset's name
   in the dataloader config. Name each data node set after its
   dataset.

Input-only datasets
   A dataset that is only an input (a forcing, for example) needs an
   encoder but no decoder.

One mesh, or one per domain
   With one shared hidden mesh, the datasets exchange information in
   the processor. For datasets over separate domains, give each its own
   hidden nodes and map datasets to meshes with ``model.hidden_nodes_name``
   (see the ``multidomain`` preset in anemoi-training).

Different resolutions
   With ``KNNEdges``, every hidden node receives the same number of
   connections from each dataset whatever its resolution. With
   ``CutOffEdges``, the number grows with the dataset resolution.

.. seealso::

   -  The ``multi``, ``multidomain`` and ``downscaling`` presets in
      anemoi-training.
   -  :ref:`anemoi-training:index-page` for how the datasets are listed
      in the dataloader.
