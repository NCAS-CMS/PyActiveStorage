.. _installation:

Installation
************

Requirements
============

PyActiveStorage requires Python 3.11 or newer. It is compatible with
``numpy >= 2``.

Recommended Conda environment
=============================

The repository's ``environment.yml`` creates a complete environment with the
runtime dependencies, test tools, and documentation tools. Install
`Miniforge <https://conda-forge.org/download/>`_ or another Conda distribution,
then obtain the repository and enter its root directory:

.. code-block:: console

    git clone https://github.com/NCAS-CMS/PyActiveStorage.git
    cd PyActiveStorage

Create and activate the environment, then install the package:

.. code-block:: console

    conda env create -f environment.yml
    conda activate activestorage
    python -m pip install -e .

The environment uses the ``conda-forge`` channel. Installing the project in
editable mode makes its Python package available in the environment.

Dependencies
============

Installing with ``pip`` installs the runtime dependencies automatically. The
main dependencies include:

* ``pyfive >= 1.2.0`` and ``numpy >= 2``
* ``h5netcdf``, ``h5py`` and ``netcdf4`` for NetCDF/HDF5 support
* ``fsspec`` and ``s3fs >= 2024.2.0`` for storage access
* ``cbor2``, ``numcodecs >= 0.12``, ``requests`` and ``ujson``

The Conda environment also includes the project's testing and documentation
tools, including Pytest, Sphinx, and the Shibuya theme.

Supported Python versions
=========================

Python 3.11 or newer is required. The project metadata lists Python 3.11
through 3.15. The scheduled and main-branch CI configuration tests those
versions on Linux and macOS; check the project's
`test workflow <https://github.com/NCAS-CMS/PyActiveStorage/actions/workflows/run-tests.yml>`_
for current results.

Running the tests
=================

With the Conda environment activated, run the test suite from the repository
root:

.. code-block:: console

    python -m pytest -n 2


Code Repositories
=================
The code and issue tracker is available at https://github.com/NCAS-CMS/PyActiveStorage