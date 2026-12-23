.. _graphs-recipe-stretched:

################
 Stretched grid
################

A stretched-grid model is a global model whose resolution is higher over
one region. It suits regional forecasting when you do not want to
manage separate boundary conditions: the rest of the globe is part of
the model, at a lower cost per node.

Two things are refined over the region:

-  the **data nodes**, by combining a regional and a global dataset with
   the anemoi-datasets ``cutout`` operation;
-  the **hidden nodes**, with ``StretchedTriNodes``, which refines the
   icosahedron more inside the region than outside it.

.. graphviz::

   digraph stretched {
      rankdir=LR;
      subgraph cluster_data {
         label="data (cutout of two datasets)"; style="rounded,dashed"; color="#4a78a8";
         region [label="regional nodes\ncutout_mask = True"];
         globe  [label="global nodes\ncutout_mask = False"];
      }
      hidden [label="hidden: StretchedTriNodes\nlam_resolution inside the region\n+ margin_radius_km\nglobal_resolution elsewhere"];
      region -> hidden [label="KNN"];
      globe  -> hidden;
      hidden -> hidden [label="MultiScale"];
      hidden -> region [label="KNN"];
      hidden -> globe;
   }

********
 Recipe
********

.. literalinclude:: yaml/stretched_grid.yaml
   :language: yaml

*****************************
 How the pieces fit together
*****************************

``CutOutMask``
   The ``cutout`` dataset concatenates the regional nodes and the
   global nodes that fall outside the region. ``CutOutMask`` marks the
   regional ones, and the hidden nodes use it, through
   ``mask_attr_name``, to know where the region is. See
   :ref:`graphs-node_attributes`.

``StretchedTriNodes``
   Builds the icosahedron to ``global_resolution`` everywhere, and to
   ``lam_resolution`` within ``margin_radius_km`` of the masked
   reference nodes. Each refinement level divides the edge length by
   two, so the difference between the two resolutions sets the ratio
   of the node spacings: here :math:`2^{8-5} = 8`.

``MultiScaleEdges``
   Connects the hidden nodes along the edges of every refinement level
   up to ``scale_resolutions``. Set it to ``lam_resolution`` so that the
   fine region is connected at its own resolution; the coarse
   connections give the long-range paths.

KNN encoder and decoder
   ``CutOffEdges`` scales its radius by the largest gap between a node
   of the target set and its nearest neighbour, that is, by the coarse
   spacing. Over the region, where the spacing is 8 times smaller, the
   same radius would hold about 64 times more nodes. A fixed number of
   neighbours gives every node the same number of connections in both
   areas. (``cutoff_distance_km`` sets a fixed radius instead, with the
   same problem.)

*****************
 Choosing values
*****************

-  ``lam_resolution`` should give hidden nodes slightly coarser than the
   regional data, as for a global model.
-  ``margin_radius_km`` extends the fine mesh beyond the regional
   data nodes. A margin of about one regional grid spacing (the
   anemoi-training preset uses 11 km) keeps fine hidden nodes around
   the regional data nodes on the border.
-  Look at the transition with ``anemoi-graphs inspect`` (see
   :ref:`cli-introduction`) before training.

.. seealso::

   -  :ref:`usage-limited_area` keeps only the region and its
      boundary.
   -  ``MutualKNNEdges`` (see :ref:`graphs-edges`) bounds the number
      of edges on both sides of the resolution transition.
