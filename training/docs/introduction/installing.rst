############
 Installing
############

****************
 Python Version
****************

anemoi-training supports Python 3.11, 3.12 and 3.13.

**************
 Installation
**************

Environments
============

We currently do not provide a conda build of anemoi-training so the
suggested installation is through Python virtual environments.

For linux the process to make and use a venv is as follows,

.. code:: bash

   python -m venv /path/to/my/venv
   source /path/to/my/venv/bin/activate

Instructions
============

To install the package, you can use the following command:

.. code:: bash

   python -m pip install anemoi-training

Optional functionality is grouped into extras:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   -  -  Extra
      -  Use it for
   -  -  ``plotting``
      -  Plotting callbacks (matplotlib, cartopy, datashader, ...). The
         default ``diagnostics`` configuration enables plot callbacks, so
         training fails with an ``ImportError`` asking for
         ``anemoi-training[plotting]`` unless this extra is installed or
         plotting is disabled.
   -  -  ``wandb``
      -  Logging to Weights & Biases.
   -  -  ``azure``
      -  Logging to MLflow on Azure ML.
   -  -  ``s3``
      -  Loading checkpoints from S3 with the checkpoint pipeline.
   -  -  ``profile``
      -  The ``anemoi-training profile`` benchmark profiler.
   -  -  ``tests``
      -  Running the test suite.
   -  -  ``docs``
      -  Building this documentation.

For example, a typical installation for training with plots is:

.. code:: bash

   python -m pip install "anemoi-training[plotting]"

.. warning::

   After installation, verify that your PyTorch build has CUDA or ROCm support:

   .. code:: bash

      # Run on a GPU node
      python -c 'import torch; print(torch.cuda.is_available())'

   If this returns ``False``, GPU training will not work. A common cause is
   installing the default ``torch`` wheel, which **on aarch64 systems does not
   include CUDA support**. In that case, reinstall PyTorch with the
   appropriate index URL, for example:

   .. code:: bash

      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

   For full instructions on installing PyTorch with CUDA support, see the
   `PyTorch installation guide <https://pytorch.org/get-started/locally/>`__.

.. literalinclude:: ../../pyproject.toml
   :language: toml
   :start-at: optional-dependencies.all
   :end-before: urls.Changelog

**********************
 Development versions
**********************

To install the most recent development version, install from github:

.. code:: bash

   python -m pip install git+https://github.com/ecmwf/anemoi-core.git#subdirectory=training

*********
 Testing
*********

To run the test suite, install anemoi-training from a clone of the
anemoi-core repository with the ``tests`` extra, then run ``pytest`` in
the ``training`` directory:

.. code:: bash

   python -m pip install -e "training[tests]"
   cd training
   pytest
