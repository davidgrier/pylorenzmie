Theory (``pylorenzmie.theory``)
================================

Calculators
-----------

:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` is the reference
implementation in NumPy. The accelerated calculators below are subclasses that
replace the inner calculation. ``pylorenzmie.theory.LorenzMie`` is
:class:`~pylorenzmie.theory.numbaLorenzMie.numbaLorenzMie` if Numba works and
the NumPy class otherwise. The GPU calculators
(:class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie`,
:class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie`) and
:class:`~pylorenzmie.theory.jaxLorenzMie.jaxLorenzMie` are never chosen
automatically. Select one by setting the environment variable
``PYLORENZMIE_BACKEND`` to ``numpy``, ``numba``, ``torch``, ``jax`` or ``cupy``
before importing pylorenzmie (a backend that cannot be loaded raises
``ImportError``), or import the class from its module. See :doc:`../quickstart`
for which one to choose. ``pylorenzmie.theory.AberratedLorenzMie`` (see
:func:`~pylorenzmie.theory.Aberrated.Aberrated`) is built on the same
calculator as ``pylorenzmie.theory.LorenzMie``; the NumPy one is
``pylorenzmie.theory.Aberrated.AberratedLorenzMie``.
:func:`~pylorenzmie.theory.model_class` returns the aberrated or the distorted
model for a named backend, which is how the ``--backend`` and ``--distorted``
options of :doc:`lmtool <../lmtool>` choose theirs.
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie` is the one
calculator for another shape, the
:class:`~pylorenzmie.theory.Spherocylinder.Spherocylinder` of a rod-like
bacterium; it needs Numba and is imported from its module.  With the
aberrations of the microscope it is
:class:`~pylorenzmie.theory.AberratedTMatrixLorenzMie.AberratedTMatrixLorenzMie`.

.. autofunction:: pylorenzmie.theory.model_class

Particles and instrument
------------------------

Instrument
----------

.. automodule:: pylorenzmie.theory.Instrument
   :members:

Particle
--------

.. automodule:: pylorenzmie.theory.Particle
   :members:

Sphere
------

.. automodule:: pylorenzmie.theory.Sphere
   :members:

LayeredSphere
-------------

.. automodule:: pylorenzmie.theory.LayeredSphere
   :members:

Spherocylinder
--------------

.. automodule:: pylorenzmie.theory.Spherocylinder
   :members:

Cluster
-------

.. automodule:: pylorenzmie.theory.Cluster
   :members:

Dimer
-----

.. automodule:: pylorenzmie.theory.Dimer
   :members:

Pair
----

.. automodule:: pylorenzmie.theory.Pair
   :members:

LorenzMie
---------

.. automodule:: pylorenzmie.theory.LorenzMie
   :members:

Aberrated
---------

.. automodule:: pylorenzmie.theory.Aberrated
   :members:

Distorted
---------

.. automodule:: pylorenzmie.theory.Distorted
   :members:

generators
----------

.. automodule:: pylorenzmie.theory.generators
   :members:

cupyLorenzMie
-------------

.. automodule:: pylorenzmie.theory.cupyLorenzMie
   :members:

numbaLorenzMie
--------------

.. automodule:: pylorenzmie.theory.numbaLorenzMie
   :members:

torchLorenzMie
--------------

.. automodule:: pylorenzmie.theory.torchLorenzMie
   :members:

torchLorenzMieBatch
-------------------

.. automodule:: pylorenzmie.theory.torchLorenzMieBatch
   :members:

TMatrixLorenzMie
----------------

.. automodule:: pylorenzmie.theory.TMatrixLorenzMie
   :members:

AberratedTMatrixLorenzMie
-------------------------

.. automodule:: pylorenzmie.theory.AberratedTMatrixLorenzMie

.. autoclass:: pylorenzmie.theory.AberratedTMatrixLorenzMie.AberratedTMatrixLorenzMie
   :no-members:

jaxLorenzMie
------------

.. automodule:: pylorenzmie.theory.jaxLorenzMie
   :members:
