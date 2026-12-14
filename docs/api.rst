.. _api-reference:

API Reference
*************

The primary public interface is :class:`activestorage.Active`. It is also
available from the package root:

.. code-block:: python

    from activestorage import Active

Active
======

.. py:class:: activestorage.Active(dataset, ncvar=None, axis=None, interface_type=None, max_threads=30, storage_options=None, active_storage_url=None, option_disable_chunk_cache=False)

   Create an interface to a variable in a NetCDF/HDF5 dataset. Dataset metadata
   is normally loaded when data is first selected.

   :param dataset: A local file path, remote URI, or an open
      ``pyfive.high_level.Dataset`` variable. A file path can be a string or
      ``pathlib.Path``; use a string for a remote URI. ``None`` is not accepted.
   :param ncvar: Name of the variable to read. Required when ``dataset`` is a
      file path or URI; not required for an open Pyfive variable.
   :param axis: An integer or iterable of integers identifying the variable
      axes to reduce. When ``None``, all axes are selected when data is first
      accessed. Reduction methods can subsequently change the selected axes.
   :param interface_type: Storage interface. When ``None``, PyActiveStorage
      attempts to infer it from the dataset location. Use ``"s3"`` or
      ``"https"`` to specify a remote interface explicitly.
   :param max_threads: Maximum number of worker threads used to process
      chunks. The default is ``30``.
   :param storage_options: Backend-specific connection options. For S3 these
      are passed to ``s3fs.S3FileSystem``; for HTTPS, ``username`` and
      ``password`` configure HTTP Basic authentication. Defaults to ``None``.
      See :doc:`Configuration <configuration>` for examples.
   :param active_storage_url: Base URL of the Reductionist service used for
      remote active-storage requests. Defaults to ``None``.
   :param option_disable_chunk_cache: If ``True``, request that Reductionist
      disable chunk caching. Defaults to ``False``.
   :raises ValueError: If the dataset is missing, a local file does not exist,
      or a variable name is missing for a path or URI.
   :raises TypeError: If a non-path dataset object is not a Pyfive variable.

   .. note::

      The current implementation initializes ``_version`` to ``1``. Remote
      Reductionist requests use ``_version = 2`` as shown in the
      :doc:`running examples <running>`. This is a private attribute, not a
      constructor argument. For S3, passing ``storage_options`` also controls
      whether ``active_storage_url`` is used instead of the configured default.

Selecting data and reducing it
==============================

Use indexing to select data. The selection follows NumPy-style integer and
slice indexing. To reduce the selected data, call ``min``, ``max``, or
``mean`` before indexing:

.. code-block:: python

    active = Active("data.nc", ncvar="temperature")
    selected = active[0:10, :, :]
    minimum = active.min(axis=(1, 2))[0:10, :, :]
    average = active.mean(axis=(0, 1, 2))[0:10, :, :]

The ``axis`` argument identifies the variable axes to reduce. If it is omitted,
the previously selected axes are retained; on first access, ``None`` defaults
to all axes. Reduction results retain their dimensions. Integer indices that
drop an axis are not supported for active reductions; use a slice instead.

There is no ``sum()`` convenience method. To request a sum, set ``method``
before indexing:

.. code-block:: python

    active.method = "sum"
    total = active[0:10, :, :]

The selected method is reset after indexing. Set it again before each
subsequent reduction.

Results and components
======================

Indexing without a reduction returns a masked NumPy array. A reduction also
returns a masked array. Set ``components = True`` to request the reduction
components and sample count instead:

.. code-block:: python

    active.components = True
    active.method = "mean"
    parts = active[0:10, :, :]
    average = parts["sum"] / parts["n"]

For a mean, the component mapping contains ``"sum"`` and ``"n"``; for other
reductions it contains the operation name and ``"n"``. Components require a
reduction method to be set.

Errors
======

Invalid dataset arguments, missing variable names, and unsupported reduction
methods raise ``ValueError`` or ``TypeError``. For failures reported by an
external reduction tool, such as Reductionist, consult that tool's
documentation to understand the error.

Attributes whose names begin with an underscore are internal implementation
details and are not part of the public API with exception to the ``_version``. 

Internal attributes
===================

The following attributes describe the current implementation. They may change
without notice; prefer the constructor arguments and public properties where
available.

* ``_version``: Selects the data access path. The default is ``1``. Version
  ``2`` uses Reductionist for S3 and HTTPS requests; version ``0`` uses the
  underlying variable directly when no reduction method is selected. Other
  version values raise ``ValueError`` when data is accessed.
* ``_axis``: The axes selected for reduction. Set through the constructor or
  the ``min()``, ``max()``, and ``mean()`` methods.
* ``_method``: The name of the selected reduction, or ``None``. Use the
  ``method`` property or reduction methods instead of setting it directly.
* ``_methods``: The mapping from reduction names to NumPy masked-array
  functions used to combine results.
* ``_components``: Stores whether to return reduction components and sample
  counts. Use the ``components`` property to set it.
* ``_ncvar``: Stores the variable name exposed by the ``ncvar`` property.
* ``_max_threads``: Stores the worker limit supplied as ``max_threads``.
