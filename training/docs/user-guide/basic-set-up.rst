##############
 Basic Set-Up
##############

Once Anemoi training is installed, you can test your installation by
running

.. code:: bash

   anemoi-training train

which will use the default configuration (``config.yaml``) to launch a
training run.

The training script will intentionally crash, because the default
configuration does not know where your data is stored.

These missing values in the configuration are placeholders for the user
to fill in marked with ``???``. You can find the default configurations
in the `Anemoi Core repository
<https://github.com/ecmwf/anemoi-core/tree/main/training>`_ under
``training/src/anemoi/training/config/``. Alternatively, the next
section shows how to :doc:`generate a user config file <configuring>`.

.. _prep-training-components:

*******************************
 Preparing training components
*******************************

Anemoi Training requires two primary components to get started:

#. **Graph Definition** from :ref:`anemoi-graphs
   <anemoi-graphs:index-page>`: This defines the nodes (for example the
   data grid and a coarser latent mesh), the edges connecting them and
   their attributes, on which the model operates.

#. **Dataset** from :ref:`anemoi-datasets <anemoi-datasets:index-page>`:
   This provides the
   training data that will be fed into the model. The dataset should be
   pre-processed and formatted according to the specifications of the
   Anemoi Datasets module.

In many cases, your organisation may already have some of these
prepared, but if not, you can follow the steps below to prepare them.

Step 1: Prepare Your Graph Definition
=====================================

The first step before training your model is to select or create a graph
definition. Anemoi Graphs provides a flexible way to define the
architecture of your machine learning model. You can either use a
predefined graph that suits common forecasting tasks or customize your
own to better fit your specific requirements.

The graph defines the nodes and the connectivity between your
datapoints. The operations and the learnable parameters are defined in
the model itself, so the graph is a description of the connectivity
within the model architecture.

You do not have to build the graph in advance: if the file given in
``system.input.graph`` does not exist, the graph is created from the
``graph`` section of the configuration at the start of training and
saved to that path.

To prepare your graph:

-  Choose an existing graph definition from Anemoi Graphs or define a
   new one that matches your forecasting needs.
-  Ensure that the graph is compatible with the input data format and
   the type of weather forecasting problem you are addressing.

Step 2: Prepare Your Dataset
============================

The next step is to prepare your dataset using Anemoi Datasets. This
dataset will be used to train the model defined by your graph.

To prepare your dataset:

-  Select a dataset from Anemoi Datasets or create a new dataset that
   includes all relevant weather variables and historical data points.
-  Pre-process the data to ensure it is in the correct format and
   structure required by the graph definition.

If you just want to try anemoi-training, :doc:`download-era5-o96`
describes how to get a ready-made ERA5 dataset.
