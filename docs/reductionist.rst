.. _reductionist:

*************
Reductionist
*************

`Reductionist <https://github.com/stackhpc/reductionist-rs>`__ is a service
that performs supported data reductions close to storage. PyActiveStorage can
send requests to a compatible Reductionist deployment.

JASMIN Wacasoft deployment
--------------------------

Reductionist is currently deployed on JASMIN's Wacasoft1 and Wacasoft2
servers at CEDA. A dedicated ``reduct`` user runs the ``reductionist``
container. Users with the appropriate access can connect from a JASMIN sci-VM,
for example:

.. code-block:: bash

    ssh reduct@wacasoft1

Once logged in, check the container's status with:

.. code-block:: bash

    podman ps --all

If the container is stopped, start it with:

.. code-block:: bash

    podman start reductionist

For further deployment information, see the
`StackHPC Reductionist deployment instructions <https://stackhpc.github.io/reductionist-rs/deployment/>`_.

Legacy configuration of a Reductionist deployment
----------------------------------------------------------------------
This section contains our legacy configuration, without using ansible. A few points on how to deploy `Reductionist <https://github.com/stackhpc/reductionist-rs>`__ on a Rocky9 cloud machine:

* 99% of the deployment documentation is found in `Reductionist's nice deployment instructions <https://stackhpc.github.io/reductionist-rs/deployment/>`_
* there are a few caveats specific to a pristine Rocky9 (and other distros) deployment though:
* (n00b step) always have a system ``pip`` by installing it with: ``python -m ensurepip --upgrade``
* system Python executable is ``python3`` - you can, of course, ``ln -s`` it to ``python``, or, better, run Ansible pointing it to the correct system Python3:

.. code-block:: bash

    ansible-playbook -i reductionist-rs/deployment/inventory reductionist-rs/deployment/site.yml -e 'ansible_python_interpreter=/usr/bin/python3'

* that call *may result* (as in our case) in an error:

.. code-block:: bash

    TASK [Ensure step RPM is installed] ****************************************************************************************************
    fatal: [localhost]: FAILED! => {"changed": false, "msg": "Failed to validate GPG signature for step-cli-0.24.4-1.x86_64: Package step-cli_0.24.4_amd643z16ickc.rpm is not signed"}

that's because, in our case, we missed the ``step-cli`` package, and a ``dfn`` install is not well liked by the system (it's not ``mamba`` business);
that gets sorted out via `Step's install docs <https://smallstep.com/docs/step-cli/installation>`_:

.. code-block:: bash

    wget https://dl.smallstep.com/cli/docs-cli-install/latest/step-cli_amd64.rpm
    sudo rpm -i step-cli_amd64.rpm
