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

.. figure:: images/reconstruction_cell.png
   :alt: Four panels: a hologram with faint rings, a bright upright rod with
         dark sides, the same rod on black, and a bright spot that is long
         in the vertical direction.

   A recorded hologram of a swimming cell of *E. coli*, and what is computed
   from it: the image refocused at the height of the cell, and the deconvolved
   volume seen from above and from the side.  The rings hardly show the shape
   and the direction of the cell; the reconstruction does.  Heights are
   negative because the cell is below the focal plane, and the side view is
   compressed along z.

The hologram comes with the package, and these lines reconstruct it.

.. code-block:: python

   import numpy as np
   from pylorenzmie.reconstruction import RayleighSommerfeld
   from pylorenzmie.theory import Instrument
   from pylorenzmie.utilities.example_hologram import example_hologram

   hologram = example_hologram('ecoli.png').data           # normalized
   instrument = Instrument(wavelength=0.640,               # μm
                           magnification=0.173,            # μm/pixel
                           n_m=1.3315)
   optics = RayleighSommerfeld(instrument, spacing=0.12)
   region = optics.region(hologram, center=(874, 199))     # pixels
   heights = np.arange(-40., -15.9, 0.25)                  # μm
   volume = optics.deconvolve(region, heights)
   place = optics.locate(region)           # height and direction of the cell

How it works
------------

A normalized hologram :math:`b(\mathbf{r})` is the interference of the light
that an object scatters, :math:`E(\mathbf{r}, 0)` in the focal plane, with the
light that passes it by, whose amplitude is 1.  If little is scattered,

.. math::

   b(\mathbf{r}) - 1 \approx 2 \,\mathrm{Re}\, E(\mathbf{r}, 0) .

The Rayleigh-Sommerfeld integral gives the field in one plane from that in
another.  It is a convolution, and so a product of Fourier transforms (Sherman,
1967): the field at a height :math:`z` is, up to a constant,

.. math::

   E(\mathbf{r}, z) = \int
   \tilde{b}(\mathbf{q}) \, e^{-i (k_z - k) z} \,
   e^{i \mathbf{q} \cdot \mathbf{r}} \, d^2q ,
   \qquad k_z = \sqrt{k^2 - q^2} ,

where :math:`\tilde{b}` is the transform of :math:`b - 1` and :math:`k` the
wavenumber of the light in the medium.  This uses the real part of the field as
if it were the field.  The part that is missing makes the twin image, which is
far out of focus where the object is (Lee and Grier, 2007).

The intensity :math:`|E|^2` in a volume is bright at the object, with a haze of
converging and diverging light above and below.  To good approximation it is
the convolution of the object with the image of a point, :math:`P`, which the
same propagator gives, so that nothing has to be measured or adjusted.
:meth:`~pylorenzmie.reconstruction.RayleighSommerfeld.RayleighSommerfeld.deconvolve`
divides by it (Dixon, Cheong and Grier, 2011), with the damping of a Wiener
filter:

.. math::

   \tilde{V} = \frac{\tilde{I} \, \tilde{P}^*}
                   {|\tilde{P}|^2 + \chi^2} ,

in three dimensions, where :math:`\tilde{I}` is the transform of
:math:`|E|^2`.  A larger ``chi`` suppresses more noise and leaves more haze.

An aggregate
------------

This makes the hologram of a loose aggregate of five spheres, and
reconstructs it.  A recorded hologram must be normalized: divided by the
background (see :doc:`quickstart`).

.. code-block:: python

   from pylorenzmie.theory import LorenzMie, Sphere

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

.. figure:: images/reconstruction_aggregate.png
   :alt: Four panels: a hologram with a complicated pattern of rings, five
         spots of which some are bright and one is dark, and five bright
         spots within five circles, from above and from the side.

   The simulated hologram, the image refocused at 12 μm, and the volume from
   above and from the side, with the true places of the spheres (circles).
   In the refocused image, spheres above that height are bright, one below it
   is dark, and the one at that height nearly vanishes, as transparent objects
   do in focus.  The volume shows all five.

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

   scattered = optics.field(region, np.array([12.]))[0]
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

The propagator, and its use for holograms:

* \G. C. Sherman, "Application of the convolution theorem to Rayleigh's
  integral formulas," *Journal of the Optical Society of America* **57**, 546
  (1967).  `doi:10.1364/JOSA.57.000546
  <https://doi.org/10.1364/JOSA.57.000546>`__
* \U. Schnars and W. P. O. Jüptner, "Digital recording and numerical
  reconstruction of holograms," *Measurement Science and Technology* **13**,
  R85-R101 (2002).  `doi:10.1088/0957-0233/13/9/201
  <https://doi.org/10.1088/0957-0233/13/9/201>`__
* \J. Garcia-Sucerquia, W. Xu, S. K. Jericho, P. Klages, M. H. Jericho and
  H. J. Kreuzer, "Digital in-line holographic microscopy," *Applied Optics*
  **45**, 836 (2006).  `doi:10.1364/AO.45.000836
  <https://doi.org/10.1364/AO.45.000836>`__
* \S.-H. Lee and D. G. Grier, "Holographic microscopy of holographically
  trapped three-dimensional structures," *Optics Express* **15**, 1505-1512
  (2007).  The method that is used here.  `doi:10.1364/OE.15.001505
  <https://doi.org/10.1364/OE.15.001505>`__
* \F. C. Cheong, B. J. Krishnatreya and D. G. Grier, "Strategies for
  three-dimensional particle tracking with holographic video microscopy,"
  *Optics Express* **18**, 13563-13573 (2010).  How it compares with fits.
  `doi:10.1364/OE.18.013563 <https://doi.org/10.1364/OE.18.013563>`__

Deconvolution:

* \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic deconvolution
  microscopy for high-resolution particle tracking," *Optics Express* **19**,
  16410-16417 (2011).  The method that is used here.
  `doi:10.1364/OE.19.016410 <https://doi.org/10.1364/OE.19.016410>`__
* \T. Latychevskaia, F. Gehri and H.-W. Fink, "Depth-resolved holographic
  reconstructions by three-dimensional deconvolution," *Optics Express* **18**,
  22527 (2010).  `doi:10.1364/OE.18.022527
  <https://doi.org/10.1364/OE.18.022527>`__

Uses:

* \F. C. Cheong and D. G. Grier, "Rotational and translational diffusion of
  copper oxide nanorods measured with holographic video microscopy," *Optics
  Express* **18**, 6555 (2010).  `doi:10.1364/OE.18.006555
  <https://doi.org/10.1364/OE.18.006555>`__
* \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic particle-streak
  velocimetry," *Optics Express* **19**, 4393 (2011).
  `doi:10.1364/OE.19.004393 <https://doi.org/10.1364/OE.19.004393>`__
* \C. Wang, X. Zhong, D. B. Ruffner, A. Stutt, L. A. Philips, M. D. Ward and
  D. G. Grier, "Holographic characterization of protein aggregates," *Journal
  of Pharmaceutical Sciences* **105**, 1074-1085 (2016).
  `doi:10.1016/j.xphs.2015.12.018
  <https://doi.org/10.1016/j.xphs.2015.12.018>`__
