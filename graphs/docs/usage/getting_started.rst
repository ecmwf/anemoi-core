.. _usage-getting_started:

#########################
 Create your first graph
#########################

In this tutorial you build the graph of a global model step by step:
first the nodes, then the encoder and decoder edges, then the processor
edges, and finally the attributes. :ref:`overview` explains what each
part is for, and :ref:`graphs-introduction` describes the sections of
a recipe.

*****************
 Nodes and edges
*****************

Start with two sets of nodes: ``data``, where the input and output
fields live, and ``hidden``, where the model works.

.. literalinclude:: yaml/nodes.yaml
   :language: yaml

Then connect them: the first entry of ``edges`` is the encoder
(``data`` to ``hidden``), the second the decoder (``hidden`` to
``data``).

.. literalinclude:: yaml/global_wo-proc.yaml
   :language: yaml

.. figure:: schemas/global_wo-proc.png
   :alt: Schema of global graph (without processor connections)
   :align: center
   :width: 250

To create the graph, run the following command:

.. code:: console

   $ anemoi-graphs create recipe.yaml graph.pt

Once the build is complete, you can print a summary of the graph using
the following command:

.. code:: console

   $ anemoi-graphs describe graph.pt

This will print the following summary:

.. literalinclude:: yaml/global_wo-proc.txt
   :language: console

To also generate interactive plots of the graph, run ``anemoi-graphs
inspect graph.pt output_folder/`` (see :ref:`cli-introduction`).

.. note::

   This graph has no edges between the hidden nodes, so it only works
   with a processor that does not need them, such as the transformer
   processor of anemoi-models.

******************************
 Adding processor connections
******************************

To add connections within the ``hidden`` nodes, to be used in the
processor, you need to add a new set of `edges` to the recipe file.
These are the `processor edges`, the third element of the ``edges``
section below.

.. literalinclude:: yaml/global.yaml
   :language: yaml

.. figure:: schemas/global.png
   :alt: Schema of global graph
   :align: center

This will generate the following graph:

.. literalinclude:: yaml/global.txt
   :language: console

*******************
 Adding attributes
*******************

When training a data-driven weather model, it is common to add
attributes to the nodes or edges. For example, you may want to add node
attributes to weight the loss function, or add edge attributes to
represent the direction of the edges.

To add attributes to the `nodes`, you must include the `attributes`
section in the `nodes` configuration. The attributes are defined as a
dictionary, where each key is the name of the attribute and each value
configures the attribute builder (``_target_`` and its arguments).

.. literalinclude:: yaml/nodes_with-attrs.yaml
   :language: yaml

To add the extra features to the edges of the graph, you need to set
them in the ``attributes`` section.

.. literalinclude:: yaml/global_with-attrs.yaml
   :language: yaml

This will generate the following graph:

.. literalinclude:: yaml/global_with-attrs.txt
   :language: console
