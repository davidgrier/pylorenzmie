Reconstructing a volume
=======================

A hologram records the light of everything in the sample, whatever its shape
and wherever it is along the optical axis.  Rayleigh-Sommerfeld
back-propagation computes from it the light in other planes, and so in a
volume, where objects appear as the places at which the light comes to a
focus.  It needs the wavelength, the size of the pixels and the index of the
medium, and **no model of the object**.  That makes it a complement to the
fits of the rest of the package, which measure size and index precisely for
the objects that a model describes:

* the shapes of irregular objects, such as aggregates of protein,
* the places of several objects in one hologram, at different heights,
* images in focus at any height, after the measurement,
* heights and directions from which to start a fit, as ``ecolitool`` does.

:class:`~pylorenzmie.reconstruction.RayleighSommerfeld.RayleighSommerfeld`
does it.

An aggregate
------------

This makes the hologram of a loose aggregate of five spheres, and
reconstructs it.  A recorded hologram must be normalized: divided by the
background (see :doc:`quickstart`).

.. code-block:: python

   import numpy as np
   from pylorenzmie.reconstruction import RayleighSommerfeld
   from pylorenzmie.theory import Instrument, LorenzMie, Sphere

   instrument = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
   places = [(-1.2, -0.6, 11.5), (0., 0., 12.), (1.1, -0.3, 12.6),
             (0.4, 1.2, 12.2), (-0.9, 0.9, 13.)]           # μm
   spheres = [Sphere(a_p=0.3,
                     n_p=1.42,
                     x_p=150. + x / 0.12,                  # pixels
                     y_p=150. + y / 0.12,
                     z_p=z / 0.12) for x, y, z in places]
   model = LorenzMie(coordinates=LorenzMie.meshgrid((301, 301)),
                     particle=spheres,
                     instrument=instrument)
   hologram = model.hologram().reshape(301, 301)

   optics = RayleighSommerfeld(instrument, spacing=0.12)
   region = optics.region(hologram, center=(150, 150))
   heights = np.arange(8., 16.1, 0.25)                     # μm
   volume = optics.deconvolve(region, heights)

``volume`` has a plane for each height, and ``region.axis`` has the
coordinates of its rows and columns, in μm from the center.  The five spheres
are its five brightest places, within about 0.1 μm of the truth in the plane
and 0.25 μm along the axis.

Seen from above and from the side
---------------------------------

The projection of the volume into the plane shows the whole object in focus,
though its parts are at different heights: more than a microscope with the
same resolution has in focus at once.  A projection along a row shows it from
the side.

.. code-block:: python

   above = volume.max(axis=0)
   side = volume.max(axis=1)

   import matplotlib.pyplot as plt
   edge = region.axis[[0, -1]]
   figure, (left, right) = plt.subplots(1, 2)
   left.imshow(above, extent=[*edge, *edge], origin='lower', cmap='gray')
   right.imshow(side,
                extent=[*edge, heights[0], heights[-1]],
                origin='lower',
                cmap='gray')

Wang *et al.* (2016) made images of protein aggregates in this way, which
resemble bright-field images at the best focus, compared their sizes with those
that fits of the Lorenz-Mie theory gave, and used them to look at the
morphology of aggregates that are far from spheres.

Refocusing
----------

:meth:`~pylorenzmie.reconstruction.RayleighSommerfeld.RayleighSommerfeld.field`
gives the scattered field itself, as complex numbers.  Added to the light that
was not scattered, 1, it gives the image that a microscope focused at that
height would record.

.. code-block:: python

   scattered = optics.field(region, [12.])[0]
   image = np.abs(1. + scattered)**2

What to expect
--------------

* The volume shows **light, not matter**.  The focus of an object is close to
  it if it is not much larger than the wavelength.  A large or strongly
  refracting object is a lens, and focuses the light beyond itself.
* The focus is **longer than it is wide**: some tenths of a micrometer across,
  and about 1 μm along the axis, or more if the region cuts off the light at
  large angles.  Deconvolution removes the haze around it and does not make it
  much shorter.
* The **twin image** is a copy of the object on the other side of the focal
  plane, out of focus at the height of the object.  Keep the object some
  micrometers away from the focal plane, and reconstruct one side of it.
* It assumes that light is scattered **once** and weakly.  In a dense sample,
  objects cast shadows on one another.
* **Spherical aberration** moves the focus along the axis, by up to a few
  micrometers, and is not corrected.
* A large volume takes less time with ``workers=-1``, which uses all of the
  processors.
* The ``radius`` of the region decides which angles are collected, and so the
  resolution: take it as large as the height, or larger, if the image
  allows.  It can hold several objects.  The light is faded out toward its
  edge.

References
----------

* \S.-H. Lee and D. G. Grier, "Holographic microscopy of holographically
  trapped three-dimensional structures," *Optics Express* **15**, 1505-1512
  (2007).
* \F. C. Cheong, B. J. Krishnatreya and D. G. Grier, "Strategies for
  three-dimensional particle tracking with holographic video microscopy,"
  *Optics Express* **18**, 13563-13573 (2010).
* \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic deconvolution
  microscopy for high-resolution particle tracking," *Optics Express* **19**,
  16410-16417 (2011).
* \C. Wang, X. Zhong, D. B. Ruffner, A. Stutt, L. A. Philips, M. D. Ward and
  D. G. Grier, "Holographic characterization of protein aggregates," *Journal
  of Pharmaceutical Sciences* **105**, 1074-1085 (2016).
