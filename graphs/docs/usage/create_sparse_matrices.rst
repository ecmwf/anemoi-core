.. _usage-create_sparse_matrices:

###########################################
 Create sparse matrices with anemoi-graphs
###########################################

Anemoi graphs supports the creation of sparse matrices using the
``export_to_sparse`` command. See the :ref:`Export To Sparse Command
<export-to-sparse-command>` for details.

The main use case in Anemoi is to create the truncation matrices used in
the models for the residual connection as explained :ref:`here
<anemoi-training:usage-field_truncation>`.

**************************
 Create your graph recipe
**************************

You can define your graph in a YAML configuration file, following the
same approach described in the other usage sections. This YAML file
should specify the nodes, edges, and any attributes required for your
graph. For more details on how to structure your recipe, refer to the
examples in the :ref:`usage-getting_started` and
:ref:`usage-limited_area` sections.

.. literalinclude:: yaml/sparse_matrices.yaml
   :language: yaml

*****************************************
 Export the sparse matrices to NPZ files
*****************************************

To export the sparse matrices, use the ``anemoi-graphs
export_to_sparse`` command as shown below. The first argument is either a
graph recipe or an existing graph (``.pt`` file). The command generates
one sparse matrix for each subgraph (set of edges) of your graph.

Each sparse matrix is saved as an independent NPZ file in the specified
output directory, named ``<attribute>-<source>_to_<target>.npz``. This
allows for easy loading and use of the matrices in downstream
applications.

For example, running the following command:

.. code:: bash

   % anemoi-graphs export_to_sparse graph_recipe.yaml truncation_matrices/ \
       --edge-attribute-name gauss_weight

will create one NPZ file per subgraph in the ``truncation_matrices/``
directory, whose non-zero values are the ``gauss_weight`` edge attribute.

***********************************************
 Select specific edges or attributes to export
***********************************************

The optional arguments ``--edge-attribute-name`` and ``--edges-name``
control what is exported:

-  ``--edge-attribute-name``: Name of the edge attribute used as the
   values of the sparse matrices. Only one attribute can be given; the
   attribute must exist in every exported subgraph and be 1-dimensional.
   If omitted, every edge gets the value 1 (adjacency matrix) and the
   files are prefixed with ``None``.

-  ``--edges-name``: Only export sparse matrices for the specified
   subgraph(s), given by their source and target node names. You can
   provide this argument multiple times to select several subgraphs. By
   default, all subgraphs are exported.

For example, to export only the ``gauss_weight`` attribute for the
``data->down`` subgraph, you can run:

.. code:: bash

   % anemoi-graphs export_to_sparse graph_recipe.yaml output_dir/ \
       --edge-attribute-name gauss_weight \
       --edges-name data down

You can select multiple subgraphs by repeating ``--edges-name``:

.. code:: bash

   % anemoi-graphs export_to_sparse graph_recipe.yaml output_dir/ \
       --edge-attribute-name gauss_weight \
       --edges-name data down \
       --edges-name down data

This flexibility allows you to generate only the sparse matrices you
need for your application, reducing storage and processing time.
