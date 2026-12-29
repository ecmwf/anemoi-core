.. _anemoi-training:

.. _index-page:

#############################################
 Welcome to `anemoi-training` documentation!
#############################################

.. warning::

   This documentation is work in progress.

*Anemoi* is a framework for developing machine learning models for
weather and climate applications. It comprises packages for preparing
training datasets, conducting ML model training and a registry for
datasets and trained models. *Anemoi* provides tools for operational
inference, including interfacing to verification software. As a
framework it seeks to handle many of the complexities that
meteorological organisations will share, allowing them to easily train
models from existing recipes but with their own data.

This package provides the *Anemoi* training functionality.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   introduction/overview
   introduction/installing
   user-guide/basic-set-up
   user-guide/download-era5-o96

.. toctree::
   :maxdepth: 1
   :caption: Configuration

   user-guide/hydra-intro
   user-guide/configuring

.. toctree::
   :maxdepth: 1
   :caption: Training your model

   user-guide/overview
   user-guide/training
   user-guide/tasks
   user-guide/training-methods
   user-guide/models
   user-guide/multi-datasets
   user-guide/multi-domain-training
   user-guide/spatial-downscaling

.. toctree::
   :maxdepth: 1
   :caption: Running and monitoring

   user-guide/evaluation
   user-guide/tracking
   checkpoint_pipeline_configuration
   checkpoint_troubleshooting

.. toctree::
   :maxdepth: 1
   :caption: Scaling and performance

   user-guide/distributed
   user-guide/performance-optimisation
   user-guide/benchmarking

.. toctree::
   :maxdepth: 1
   :glob:
   :caption: Reference

   modules/*

.. toctree::
   :maxdepth: 1
   :caption: Developer guide

   contributing
   checkpoint_integration

.. toctree::
   :maxdepth: 1
   :caption: FAQ / Troubleshooting

   troubleshooting

*****************
 Anemoi packages
*****************

-  :ref:`anemoi-utils <anemoi-utils:index-page>`
-  :ref:`anemoi-transform <anemoi-transform:index-page>`
-  :ref:`anemoi-datasets <anemoi-datasets:index-page>`
-  :ref:`anemoi-models <anemoi-models:index-page>`
-  :ref:`anemoi-graphs <anemoi-graphs:index-page>`
-  :ref:`anemoi-training <anemoi-training:index-page>`
-  :ref:`anemoi-inference <anemoi-inference:index-page>`
-  :ref:`anemoi-registry <anemoi-registry:index-page>`

*********
 License
*********

*Anemoi* is available under the open source `Apache License`__.

.. __: http://www.apache.org/licenses/LICENSE-2.0.html
