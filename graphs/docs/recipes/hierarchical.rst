.. _graphs-recipe-hierarchical:

####################
 Hierarchical graph
####################

A hierarchical graph has several hidden node sets, from fine to coarse.
The model moves the latent state from the finest level to the coarsest
and back, as a U-Net does on images. Information travels far in a few
steps on the coarse levels, and the fine levels keep the detail.

Use it with ``AnemoiModelEncProcDecHierarchical`` in anemoi-models,
which reads the levels from ``model.hidden_nodes_name``, finest first:

.. code:: yaml

   model:
     model:
       _target_: anemoi.models.models.AnemoiModelEncProcDecHierarchical
       hidden_nodes_name: ["hidden_1", "hidden_2", "hidden_3"]

.. graphviz::

   digraph hierarchical {
      rankdir=TB;
      data     [label="data (o96)"];
      hidden_1 [label="hidden_1 (TriNodes, resolution 5)"];
      hidden_2 [label="hidden_2 (TriNodes, resolution 4)"];
      hidden_3 [label="hidden_3 (TriNodes, resolution 3)"];
      data -> hidden_1 [label="CutOff"];
      hidden_1 -> data [label="KNN"];
      hidden_1 -> hidden_2 [label="CutOff (fine → coarse)"];
      hidden_2 -> hidden_3 [label="CutOff"];
      hidden_3 -> hidden_2 [label="KNN (coarse → fine)"];
      hidden_2 -> hidden_1 [label="KNN"];
      hidden_1 -> hidden_1 [label="MultiScale"];
      hidden_2 -> hidden_2;
      hidden_3 -> hidden_3;
   }

********
 Recipe
********

.. literalinclude:: yaml/hierarchical.yaml
   :language: yaml

***********
 The edges
***********

Encoder and decoder
   Only the finest level is connected to the data nodes, as in a
   single-level graph.

Fine to coarse
   ``CutOffEdges`` with a ``cutoff_factor`` above 1, so that every
   coarse node gathers all the fine nodes around it and no fine node is
   left out.

Coarse to fine
   ``KNNEdges``, so that every fine node reads the same number of
   coarse nodes.

Same level
   One processor graph per level. The model always processes the
   coarsest level; it also processes the other levels when
   ``enable_hierarchical_level_processing`` is set. Without it, the
   same-level edges of the finer levels can be left out.

*****************
 Choosing values
*****************

-  Each ``TriNodes`` resolution step has about four times fewer nodes:
   resolutions 5, 4 and 3 have 10,242, 2,562 and 642 nodes.
-  The latent width doubles at each coarser level while the number of
   nodes drops by four, so each level holds about half the activations
   of the level below it.
-  Two or three levels are usually enough at o96. The coarsest level
   should still resolve the large-scale patterns of the data.

.. seealso::

   The ``hierarchical_*`` presets in anemoi-training.
