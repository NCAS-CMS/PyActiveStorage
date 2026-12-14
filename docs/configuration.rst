.. _configuration:

Configuration
*************

PyActiveStorage takes the dataset location and variable name when you create an
``Active`` object. For remote active-storage operations, also provide the URL
of a Reductionist service that can access the dataset.

.. note::

    The current implementation defaults to ``_version = 1``. To send remote
    requests to Reductionist, set ``active._version = 2`` as shown below.
    ``_version`` is an internal attribute, not a constructor argument.

S3-compatible storage
=====================

Pass the S3 credentials and endpoint in ``storage_options``. These options use
the format accepted by ``s3fs``:

.. code-block:: python

    import os

    from activestorage.active import Active

    storage_options = {
        "key": os.environ["S3_ACCESS_KEY"],
        "secret": os.environ["S3_SECRET_KEY"],
        "client_kwargs": {
            "endpoint_url": "https://s3.example.org",
        },
    }

    active = Active(
        "example-bucket/path/to/file.nc",
        ncvar="temperature",
        interface_type="s3",
        storage_options=storage_options,
        active_storage_url="https://reductionist.example.org/",
    )
    active._version = 2

Replace the example endpoint and object path with values for your S3-compatible
store. ``active_storage_url`` must point to a reachable Reductionist service
configured to access that store.

For a publicly readable bucket that does not require credentials, set
``anon`` to ``True`` instead of supplying ``key`` and ``secret``:

.. code-block:: python

    from activestorage.active import Active

    storage_options = {
        "anon": True,
        "client_kwargs": {
            "endpoint_url": "https://s3.example.org",
        },
    }

    active = Active(
        "example-public-bucket/path/to/file.nc",
        ncvar="temperature",
        interface_type="s3",
        storage_options=storage_options,
        active_storage_url="https://reductionist.example.org/",
    )
    active._version = 2

The credentials in ``storage_options`` are used to read dataset metadata.
For Reductionist requests, the client also uses the supplied S3 key and
secret as HTTP Basic authentication credentials. Only use credentials with a
service you trust. Keep them out of source code and use environment variables
or another secure credential store.

.. warning::

    The current Reductionist client disables TLS certificate verification
    when no CA certificate is configured. For S3 requests it uses
    ``S3_ACTIVE_STORAGE_CACERT`` from ``activestorage.config``.

HTTPS
=====

For a publicly accessible HTTPS dataset, provide its full URL and the ``interface_type`` is inferred automatically. Together with the Reductionist service URL, No ``storage_options`` are needed:

.. code-block:: python

    from activestorage.active import Active

    active = Active(
        "https://data.example.org/path/to/file.nc",
        ncvar="temperature",
        active_storage_url="https://reductionist.example.org/",
    )
    active._version = 2

For data that is not publicly accessible, pass its HTTP Basic authentication
credentials as ``username`` and ``password`` in ``storage_options``:

.. code-block:: python

    import os

    from activestorage.active import Active

    storage_options = {
        "username": os.environ["HTTPS_USERNAME"],
        "password": os.environ["HTTPS_PASSWORD"],
    }

    active = Active(
        "https://data.example.org/path/to/file.nc",
        ncvar="temperature",
        interface_type="https",
        storage_options=storage_options,
        active_storage_url="https://reductionist.example.org/",
    )
    active._version = 2

These credentials are only needed when the data is not publicly accessible.
The credentials in ``storage_options`` are used to read dataset metadata and
are also passed as HTTP Basic authentication credentials to Reductionist.
Only use credentials with a service you trust. Keep them out of source code
and use environment variables or another secure credential store. Support
for URLs behind credentials is planned for the near future.

.. warning::

    The current Reductionist client disables TLS certificate verification
    when no CA certificate is configured. The current HTTPS-data path does
    not pass a CA certificate to the Reductionist session. Take this into
    account when deploying or using the service.

See :doc:`Running <running>` for examples of selecting data and requesting
reductions.
