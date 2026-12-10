.. _output:

******
Output
******

PyActiveStorage returns data subset or the result of a reduction. The result
depends on the selection, reduction axes, and ``components`` setting.

Selections and reductions
=========================

Selecting data without a reduction returns a NumPy masked array. Integer
indices can drop dimensions from a selection. Reductions return masked arrays
with reduced dimensions retained with size one:

.. code-block:: python

    from activestorage import Active

    active = Active("data.nc", ncvar="temperature")
    selected = active[0:10, :, :]
    minimum = active.min(axis=(1, 2))[0:10, :, :]
    assert minimum.shape == (10, 1, 1)

For a three-dimensional variable, ``minimum`` has one value per selected
element of the first axis, with the other two dimensions retained with size
one. Use slices rather than integer indices for reductions: indices that drop
an axis are not supported for active reductions.

If no axes have been specified when data is first accessed, all variable axes
are selected. The selected axes are retained for subsequent operations until
changed by a reduction method. See :doc:`API Reference <api>` for details.

Missing data
============

Results use NumPy masks to represent missing or invalid values. The client
defines such values with the variable's ``_FillValue``, ``missing_value``, ``valid_min``,
``valid_max`` and ``valid_range`` attributes when present. A reduction with
no valid contributing values is masked. Inspect the result's ``mask`` or use
NumPy masked-array operations when working with missing data.

Reduction components
====================

Set ``components`` to ``True`` before a reduction to receive a dictionary
instead of the final result:

.. code-block:: python

    active.components = True
    parts = active.mean(axis=(1, 2))[0:10, :, :]
    average = parts["sum"] / parts["n"]
    active.components = False

For a mean, the dictionary contains ``"sum"`` and the count ``"n"``.
For minimum, maximum, or sum, it contains the operation name (``"min"``,
``"max"``, or ``"sum"``) and ``"n"``. Components retain the original number
of dimensions. ``components = True`` requires a reduction method; reset it
to ``False`` before selecting unreduced data. When ``n == 0``, the reduced value is masked and treated as missing data.