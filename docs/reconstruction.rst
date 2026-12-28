Holographic reconstruction
==========================

A hologram looks like a flat pattern of rings, but it encodes the light
scattered by everything in the sample, in three dimensions.
:class:`~pylorenzmie.reconstruction.RayleighSommerfeld.RayleighSommerfeld`
recovers that light.  From a single hologram it can

* **refocus** the image at any height, after the experiment is over;
* **reconstruct a volume** that shows where objects are and what shape they
  have;
* **find** every object in the field of view; and
* **locate** a small object and measure its orientation in the plane.

Reconstruction needs to know the wavelength, the size of a pixel and the
refractive index of the medium, but it assumes nothing about the objects.
That makes it the natural choice for irregular objects such as protein
aggregates, for which there is no simple model.  When there is a model,
fitting it gives more precise sizes and refractive indexes, and reconstruction
supplies good starting values.

.. figure:: images/reconstruction_cell.png
   :alt: Four panels: a hologram with faint rings, a bright upright rod with
         dark sides, the same rod on black, and a bright spot that is long
         in the vertical direction.

   A swimming *E. coli* cell.  The recorded hologram (left) gives little hint
   of the cell's shape.  Refocusing to the plane of the cell reveals a rod.
   The deconvolved volume isolates the cell from its surroundings, seen here
   from above and from the side.  The side view is compressed along z.

A first reconstruction
----------------------

The hologram in the figure is included with the package.  It has already been
normalized, which means divided by the background so that an empty field has
the value 1.  See :doc:`quickstart` for how to normalize your own.

.. code-block:: python

   import numpy as np
   from pylorenzmie.reconstruction import RayleighSommerfeld
   from pylorenzmie.theory import Instrument
   from pylorenzmie.utilities.example_hologram import example_hologram

   hologram = example_hologram('ecoli.png').data
   instrument = Instrument(wavelength=0.640,         # in vacuum [μm]
                           magnification=0.173,      # [μm/pixel]
                           n_m=1.3315)               # water
   rs = RayleighSommerfeld(instrument, spacing=0.12)

   # select the neighborhood of one cell
   region = rs.region(hologram, center=(874, 199))   # [pixels]

   # reconstruct the volume between 16 and 40 μm below the focal plane
   heights = np.arange(-40., -15.9, 0.25)            # [μm]
   volume = rs.deconvolve(region, heights)

The first index of ``volume`` is the height, and the others are the row and
the column.  Their coordinates, in micrometers from the center of the region,
are in ``region.axis``.  Heights are measured from the focal plane of the
microscope, and are negative here because the cell is below it.

To obtain the position and orientation of the cell without computing a volume,
use ``locate``:

.. code-block:: python

   place = rs.locate(region)      # x_p, y_p, z_p [pixels], phi [rad], aspect

If you do not know where the objects are, ``find`` searches the whole image:

.. code-block:: python

   places = rs.find(hologram)     # x_p, y_p [pixels] and brightness

How it works
------------

Back-propagation
~~~~~~~~~~~~~~~~

A normalized hologram, :math:`b(\mathbf{r})`, records the interference between
the illumination, whose amplitude is 1, and the field scattered by the sample,
:math:`E(\mathbf{r}, z)`, in the focal plane, :math:`z = 0`.  When the
scattering is weak,

.. math::

   b(\mathbf{r}) - 1 \approx 2 \,\mathrm{Re}\, E(\mathbf{r}, 0) ,

so subtracting the background leaves the scattered field, apart from its
imaginary part.

The Rayleigh-Sommerfeld diffraction integral carries the field from one plane
to another.  The integral is a convolution (Sherman, 1967), and so becomes a
simple product in Fourier space:

.. math::

   E(\mathbf{r}, z) = \int
   \tilde{b}(\mathbf{q}) \, e^{-i (k_z - k) z} \,
   e^{i \mathbf{q} \cdot \mathbf{r}} \, d^2q ,
   \qquad k_z = \sqrt{k^2 - q^2} ,

up to a constant factor.  Here, :math:`\tilde{b}(\mathbf{q})` is the Fourier
transform of :math:`b(\mathbf{r}) - 1`, and :math:`k` is the wavenumber of
light in the medium.  Each plane therefore costs one fast Fourier transform.

The missing imaginary part has a consequence: every object acquires a twin on
the opposite side of the focal plane.  At the height of the object, its twin
is so far out of focus that it contributes only a faint background (Lee and
Grier, 2007).

Deconvolution
~~~~~~~~~~~~~

Stacking planes gives the intensity :math:`I = |E|^2` throughout a volume.
Each object appears as a bright spot, blurred by the light that converges onto
it and diverges from it.  To a good approximation, this is the true
distribution of scatterers convolved with the image of a single point,
:math:`P`.  The same propagator predicts :math:`P` exactly, so there is
nothing to measure or calibrate, and the blur can be divided out (Dixon,
Cheong and Grier, 2011):

.. math::

   \tilde{V} = \frac{\tilde{I} \, \tilde{P}^*}
                   {|\tilde{P}|^2 + \chi^2} ,

where the tildes denote three-dimensional Fourier transforms.  The parameter
:math:`\chi`, the argument ``chi`` of ``deconvolve``, keeps noise from being
amplified.  Increase it if the volume looks noisy, and decrease it if too much
blur remains.

Example: an irregular aggregate
-------------------------------

Simulating a hologram provides a test for which the answer is known.  This
aggregate consists of five spheres at different heights:

.. code-block:: python

   from pylorenzmie.theory import LorenzMie, Sphere

   instrument = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
   places = [(-1.2, -0.6, 11.5), (0., 0., 12.), (1.1, -0.3, 12.6),
             (0.4, 1.2, 12.2), (-0.9, 0.9, 13.)]     # x, y, z [μm]
   spheres = [Sphere(a_p=0.3,
                     n_p=1.42,
                     x_p=150. + x / 0.12,            # [pixels]
                     y_p=150. + y / 0.12,
                     z_p=z / 0.12) for x, y, z in places]
   model = LorenzMie(coordinates=LorenzMie.meshgrid((301, 301)),
                     particle=spheres,
                     instrument=instrument)
   hologram = model.hologram().reshape(301, 301)

   rs = RayleighSommerfeld(instrument, spacing=0.12)
   region = rs.region(hologram, center=(150, 150))
   heights = np.arange(8., 16.1, 0.25)               # [μm]
   volume = rs.deconvolve(region, heights)

.. figure:: images/reconstruction_aggregate.png
   :alt: Four panels: a hologram with a complicated pattern of rings, five
         spots of which some are bright and one is dark, and five bright
         spots within five circles, from above and from the side.

   Reconstruction of the simulated aggregate.  Circles mark the true positions
   of the spheres.  No single plane brings all of the spheres into focus, but
   the deconvolved volume resolves all five, to within 0.1 μm in the plane and
   0.25 μm along the optical axis.

Projections
~~~~~~~~~~~

Projecting the volume onto the plane gives a synthetic image in which the
entire object is in focus, whatever its extent in depth:

.. code-block:: python

   from_above = volume.max(axis=0)
   from_the_side = volume.max(axis=1)

Such projections resemble bright-field images, but have a much greater depth
of focus.  Wang *et al.* (2016) used them to image protein aggregates, and to
compare the aggregates' shapes with the sizes obtained by fitting.

Refocused images
~~~~~~~~~~~~~~~~

To see what the microscope would have recorded had it been focused on a
different plane, compute the scattered field there and add back the
illumination:

.. code-block:: python

   field = rs.field(region, np.array([12.]))[0]      # at 12 μm
   refocused = np.abs(1. + field)**2

The second panel of the figure is this image.  Spheres above the plane look
bright and the one below it looks dark.  The sphere that lies in the plane
almost disappears, because a transparent object has little contrast when it is
in focus.

Limitations
-----------

**Resolution is poorer along the optical axis.**
   Details as fine as a few tenths of a micrometer are resolved in the plane,
   but only about 1 μm along the axis.  Deconvolution suppresses the blur
   around an object without sharpening this limit much.

**The volume maps light, not material.**
   Brightness does not measure refractive index.  Objects much larger than the
   wavelength act as lenses, and appear where they focus the light rather than
   where they are.

**Scattering must be weak.**
   Reconstruction assumes that light scatters only once.  In a dense sample,
   objects cast shadows on one another.

**The sample must be to one side of the focal plane.**
   Objects within a few micrometers of the focal plane overlap their twins.
   Reconstruct one side of the plane at a time.

**Spherical aberration shifts heights.**
   It moves the apparent height of every object, by up to a few micrometers,
   and is not corrected.

Choosing the settings
---------------------

``radius``
   The radius of the region sets the largest scattering angle that is
   collected, and so the resolution.  Make it at least as large as the
   object's distance from the focal plane if the image allows.

``spacing``
   The pixels of the reconstruction can be no larger than this.  The default,
   0.25 μm, is quick, and 0.12 μm gives smoother images.

``workers``
   Set this to -1 to use every processor for a large volume.

References
----------

Rayleigh-Sommerfeld propagation and digital holography:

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
  (2007).  The back-propagation method used here.  `doi:10.1364/OE.15.001505
  <https://doi.org/10.1364/OE.15.001505>`__
* \F. C. Cheong, B. J. Krishnatreya and D. G. Grier, "Strategies for
  three-dimensional particle tracking with holographic video microscopy,"
  *Optics Express* **18**, 13563-13573 (2010).  A comparison with fits.
  `doi:10.1364/OE.18.013563 <https://doi.org/10.1364/OE.18.013563>`__

Deconvolution:

* \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic deconvolution
  microscopy for high-resolution particle tracking," *Optics Express* **19**,
  16410-16417 (2011).  The deconvolution method used here.
  `doi:10.1364/OE.19.016410 <https://doi.org/10.1364/OE.19.016410>`__
* \T. Latychevskaia, F. Gehri and H.-W. Fink, "Depth-resolved holographic
  reconstructions by three-dimensional deconvolution," *Optics Express* **18**,
  22527 (2010).  `doi:10.1364/OE.18.022527
  <https://doi.org/10.1364/OE.18.022527>`__

Applications:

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
