.. _installation:

Installation
************

Requirements
============

PyActiveStorage requires Python 3.11 or newer. It is compatible only with ``numpy >= 2``.

Installing PyActiveStorage
==========================

Create and activate a Conda environment with Python 3.11 or newer. If needed,
install `Miniforge <https://conda-forge.org/download/>`_ or another Conda
distribution first:

.. code-block:: console

    conda create --name activestorage --channel conda-forge python=3.11
    conda activate activestorage

Then install PyActiveStorage from PyPI with ``pip``:

.. code-block:: console

    python -m pip install PyActiveStorage

This installs the package and its runtime dependencies into the Conda
environment. For development setup, see :ref:`developer-installation` below.

Dependencies
============

Installing with ``pip`` installs the runtime dependencies automatically. The
main dependencies include:

* ``pyfive`` and ``numpy``
* ``h5netcdf``, ``h5py`` and ``netcdf4`` for NetCDF/HDF5 support
* ``fsspec`` and ``s3fs`` for storage access
* ``cbor2``, ``numcodecs``, ``requests`` and ``ujson``

Supported Python versions
=========================

Python 3.11 or newer is required. The project metadata lists Python 3.11
through 3.15. The scheduled and main-branch CI configuration tests those
versions on Linux and macOS; check the project's
`test workflow <https://github.com/NCAS-CMS/PyActiveStorage/actions/workflows/run-tests.yml>`_
for current results.

.. _developer-installation:

Developer installation
======================

To work on PyActiveStorage, install `Miniforge
<https://conda-forge.org/download/>`_ or another Conda distribution, then
clone the repository and enter its root directory:

.. code-block:: console

    git clone https://github.com/NCAS-CMS/PyActiveStorage.git
    cd PyActiveStorage

The repository's ``environment.yml`` creates an environment with the runtime
dependencies, test tools, and documentation tools. Create and activate it,
then install the project in editable mode:

.. code-block:: console

    conda env create -f environment.yml
    conda activate activestorage
    python -m pip install -e .

The Conda environment uses the ``conda-forge`` channel. Editable mode makes
changes in the working tree available without reinstalling the package.

Running the tests
=================

With the Conda environment activated, run the test suite from the repository
root:

.. code-block:: console

    python -m pytest -n 2


Code Repositories
=================
The code and issue tracker is available at https://github.com/NCAS-CMS/PyActiveStorage