Supported tools
***************

PyActiveStorage can be used in workflows with other tools. Active-storage
availability depends on the tool version, the operation, and the data and
storage configuration.

cf-python
=========

`cf-python <https://ncas-cms.github.io/cf-python/>`_ is an Earth science data
analysis library. It has configuration options for enabling active-storage
reductions and selecting an active-storage service URL:

.. code-block:: python

    import cf

    cf.configuration(
        active_storage=True,
        active_storage_url="https://reductionist.example.org/",
    )

Replace the example URL with a service that can access your data. Consult the
`cf-python configuration reference
<https://ncas-cms.github.io/cf-python/function/cf.configuration.html>`_ for
the available settings, and the cf-python documentation the available settings, and the `cf-python documentation <https://ncas-cms.github.io/cf-python/analysis.html#active-storage-collapses>`_ for supported for supported 
operations and data access.

xconv2
======

`xconv2 <https://github.com/NCAS-CMS/xconv2>`_ provides a graphical interface
for working with weather and climate data and can be used in workflows
involving PyActiveStorage. Consult the xconv2 project for its current
installation instructions and active-storage support.
