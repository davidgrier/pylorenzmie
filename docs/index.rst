pylorenzmie
===========

pylorenzmie measures microscopic objects from their holograms.  It fits the
pattern of rings that an in-line holographic microscope records with the
Lorenz-Mie theory of light scattering, which gives the position of a colloidal
particle in three dimensions, its size and its refractive index.  It can also
reconstruct objects for which there is no model, and follow swimming bacteria.

To see it, with a hologram that is included:

.. code-block:: bash

   pip install "pylorenzmie[numba,pyqt6]"
   lmtool

.. figure:: lmtool/LMTool_FitWidget.png
   :alt: A window with three images: a pattern of rings, a smooth pattern like
         it, and the difference between them.
   :width: 80%

   The hologram of a sphere (left), the fitted model (center) and what the
   model leaves (right).

To fit holograms in Python, start with :doc:`quickstart`.  To work without
programming, start with :doc:`lmtool` for spheres, or :doc:`ecolitool` for
bacteria.  To see an object of any shape, start with :doc:`reconstruction`.

.. toctree::
   :maxdepth: 1
   :caption: Start

   quickstart
   conventions

.. toctree::
   :maxdepth: 1
   :caption: Programs

   lmtool
   ecolitool

.. toctree::
   :maxdepth: 1
   :caption: Methods

   reconstruction
   celltracker
   motionblur
   training

.. toctree::
   :maxdepth: 1
   :caption: Extend pylorenzmie

   architecture
   extending

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   references

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
