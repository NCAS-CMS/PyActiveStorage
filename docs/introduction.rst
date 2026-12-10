Introduction
************

Overview
=====================
PyActiveStorage is a Python client for working with netCDF and HDF5 datasets stored in local files or remote S3-compatible and HTTPS storage. It lets users request supported reductions over data selections. For remote data, a compatible Reductionist service can perform reductions near the storage, so users may not need to download the complete dataset.

When datasets are large, storage is remote, or network bandwidth is limited, PyActiveStorage can be useful. By requesting data reduction instead of moving all the source data, a workflow can reduce data transfer. The benefit depends on the dataset, its chunking, the operation, and the storage and network setup. We anticipate this technology will be game-changing for remote access to data, particularly where there is insufficient local storage to make copies of data, or those with low-bandwidth networks, although anyone can benefit from minimising network contention and reducing the carbon cost of moving data.

We have implemented active storage which supports a limited set of data reduction operations (See :doc:`the API reference <api>` for more details). For remote S3-compatible or HTTPS data, PyActiveStorage works with a `Reductionist <https://github.com/stackhpc/reductionist-rs>`_ service to perform reductions on data chunks near the storage. This is production ready and is deployed at CEDA-JASMIN which is currently being used (See :doc:`the Reductionist guide <reductionist>` for more information). A reachable, compatible Reductionist service which can read the JSON requests sent by the PyActiveStorage client is required for this remote active-storage workflow.


How it works
=====================
Below is a schematic of how the PyActiveStorage works with Reductionist. 

.. figure:: /figures/HowItWorks.png
   :align: center
   :width: 70%
   :alt: Diagram showing PyActiveStorage, Reductionist and data reductions.

Where to go next
=====================
* :doc:`Installation <installation>` explains how to install PyActiveStorage.
* :doc:`Configuration <configuration>` describes configuring access to remote data.
* :doc:`Running <running>` provides usage examples.
* :doc:`Output <output>` explains results, axes and missing data.
* :doc:`Reductionist <reductionist>` will provide an overview of the Reductionist service provided and its current deployment
* :doc:`Supported tools <support>` introduces tools used in PyActiveStorage workflows, such as cf-python and xconv2.