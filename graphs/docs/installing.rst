.. _installing-graphs:

############
 Installing
############

****************
 Python Version
****************

anemoi-graphs supports Python 3.11, 3.12 and 3.13 (``requires-python =
">=3.11,<3.14"``).

**************
 Installation
**************

Environments
============

We currently do not provide a conda build of anemoi-graphs so the
suggested installation is through Python virtual environments.

For linux the process to make and use a venv is as follows,

.. code:: bash

   python -m venv /path/to/my/venv
   source /path/to/my/venv/bin/activate

Instructions
============

To install the package, you can use the following command:

.. code:: bash

   python -m pip install anemoi-graphs

Some node builders and attributes need optional dependencies, grouped
in extras:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   -  -  Extra
      -  Installs
      -  Needed for
   -  -  ``anemoi``
      -  ``anemoi-datasets``
      -  ``AnemoiDatasetNodes`` and the attributes that read an anemoi
         dataset (``CutOutMask``, ``GridsMask``,
         ``NonmissingAnemoiDatasetVariable``,
         ``NonzeroAnemoiDatasetVariable``,
         ``AnemoiDatasetVariableWeights``)
   -  -  ``tri``
      -  ``trimesh``
      -  ``TriNodes``, ``LimitedAreaTriNodes``, ``StretchedTriNodes`` and
         ``MultiScaleEdges`` on them
   -  -  ``hex``
      -  ``h3``
      -  ``HexNodes``, ``LimitedAreaHexNodes`` and ``MultiScaleEdges`` on
         them
   -  -  ``healpix``
      -  ``healpy``
      -  ``HEALPixNodes``, ``LimitedAreaHEALPixNodes`` and
         ``HEALPixMultiScaleEdges``
   -  -  ``xarray``
      -  ``xarray``, ``netcdf4``, ``zarr``
      -  ``XArrayNodes``, and the ICON builders (``ICONCellGridNodes``,
         ``ICONMultiMeshNodes``, ``ICONTopological*Edges``), which read
         NetCDF grid files
   -  -  ``all``
      -  all of the above
      -
   -  -  ``docs``, ``tests``, ``dev``
      -  documentation, test and development tools (``dev`` = ``docs`` +
         ``tests``)
      -

For example:

.. code:: bash

   python -m pip install "anemoi-graphs[all]"     # all optional builders
   python -m pip install "anemoi-graphs[anemoi,tri]"  # anemoi datasets + TriNodes

**********************
 Development versions
**********************

To install the most recent development version, install from github:

.. code::

   $ python -m pip install git+https://github.com/ecmwf/anemoi-core.git#subdirectory=graphs

*********
 Testing
*********

To run the test suite after installing anemoi-graphs, install (via pypi)
`py.test <https://pytest.org>`__ and run ``pytest`` in the ``graphs``
directory of the anemoi-core repository.
