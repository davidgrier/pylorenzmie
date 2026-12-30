Measuring motion from blurred holograms
=======================================

A particle that moves while the shutter of the camera is open leaves a blurred
hologram.  The rings lose contrast along the direction of motion, and keep it
along the sides.  :class:`~pylorenzmie.analysis.MotionBlur.MotionBlur` measures
this difference to find how far the particle moved, and in which direction,
from a single image.  It does not need the size or the refractive index of the
particle.

The idea is that of Dixon, Cheong and Grier, who introduced holographic
particle-streak velocimetry in 2011 [1]_.

.. figure:: images/motionblur.png
   :alt: Two patterns of rings, one sharp and one whose outer rings fade along
         a diagonal, and a graph in which the measured displacement follows the
         true one.
   :width: 100%

   Simulated holograms of a sphere that stands still (left), and that moves by
   8 pixels along the arrow during the exposure (center).  Right: measured
   displacements of simulated spheres with realistic noise.

.. note::

   ``MotionBlur`` is a prototype.  It has been tested with simulated
   holograms, and not yet with recorded ones whose exposure time is known.

One particle
------------

This example makes the hologram of a moving sphere, and measures the motion:

.. code-block:: python

   import numpy as np
   from pylorenzmie.analysis import Hologram, MotionBlur
   from pylorenzmie.analysis.MotionBlur import blurred
   from pylorenzmie.theory import Instrument, LorenzMie, Sphere

   instrument = Instrument(wavelength=0.447,        # in vacuum [μm]
                           magnification=0.120,     # [μm/pixel]
                           n_m=1.34)                # water
   sphere = Sphere(x_p=250, y_p=250, z_p=800, a_p=0.5, n_p=1.60)
   blank = Hologram(np.ones((501, 501)))
   model = LorenzMie(coordinates=blank.flat_coordinates,
                     particle=sphere,
                     instrument=instrument)
   still = model.hologram().reshape(blank.shape)
   image = blurred(still, 7., 4.)       # moves 7 pixels in x and 4 in y

   blur = MotionBlur(instrument)
   result = blur.measure(image, x_p=250, y_p=250, z_p=800)
   print(result.displacement, np.degrees(result.direction))

The image must be normalized, with a background of 1.  The center can be a few
pixels off, because the measurement refines it.  The height, in pixels, comes
from an estimate or a fit.

``pvalue`` is the chance that noise alone looks as blurred as this.  Check it
before you use ``displacement`` or ``direction``, which have some value even if
the particle does not move.

All the particles of an image
-----------------------------

``analyze`` measures every particle in a table, such as the results of a
:class:`~pylorenzmie.analysis.Frame.Frame`:

.. code-block:: python

   import pandas as pd

   particles = pd.DataFrame(dict(x_p=[250.], y_p=[250.], z_p=[800.]))
   blurs = blur.analyze(image, particles)
   shared = blur.combine(blurs)
   print(shared.displacement, shared.pvalue)

``combine`` finds the motion that the particles share.  A flow can show in all
of them together when it is too slow to show in any one.  Give it several
images by joining their tables with ``pandas.concat``.  Particles whose rings
overlap those of a neighbor have ``isolated`` set to False, and are left out.

Speed, from the exposure time
-----------------------------

If you know the exposure time, in seconds:

.. code-block:: python

   velocities = blur.velocity(blurs, exposure=0.002)
   print(velocities[['speed', 'dspeed', 'direction']])

The speed is in micrometers per second.  A blurred image looks the same for
motion in opposite directions, so the direction is known up to half a turn.

Exposure time, from the speed
-----------------------------

If you follow the particles from frame to frame, you know their velocities, and
the blurring gives the exposure time.  Add the columns ``v_x`` and ``v_y``, in
micrometers per second, to the results of ``analyze`` for many images, and the
number of each particle as ``particle``.  Here, made-up measurements take the
place of a movie:

.. code-block:: python

   rng = np.random.default_rng(0)
   speed = rng.uniform(100., 800., 60)              # along x [μm/s]
   moved = speed * 0.001 / instrument.magnification      # in 1 ms [pixels]
   tracked = pd.DataFrame(dict(blur_c=moved ** 2 + rng.normal(8., 2., 60),
                               blur_s=rng.normal(0., 2., 60),
                               dblur=2.,
                               v_x=speed,
                               v_y=0.,
                               particle=np.arange(60)))
   found = blur.exposure(tracked)
   print(found.time, found.limit, found.pvalue)
   blur.background = found.background

If ``pvalue`` is not small, the blurring does not grow with the speed: the
exposure is too short to measure, and only ``limit``, its upper limit, has a
meaning.

Blurring that is not motion
---------------------------

Something in the microscope can weaken the rings in one direction for every
particle, whatever its speed.  Vibration can do this [3]_.  Such a part is
constant, while blurring by motion grows as the square of the speed, so
``exposure`` can tell them apart if the particles have different speeds.  It
returns the constant part as ``background``.  Assign it to the ``background``
of the ``MotionBlur``, as above, and it is subtracted from every later
measurement.  Without this step, a speed can be wrong although its ``pvalue``
is small.

How it works
------------

The recorded image is the average of the image without motion over the path of
the particle [1]_ [2]_.  For a straight displacement :math:`L` in the direction
:math:`\phi`, the contrast of rings with the wavenumber :math:`q` is multiplied
by

.. math::

   w(r, \theta) = \mathrm{sinc}\left(
       \tfrac{1}{2} \, q L \cos(\theta - \phi)\right)
   \approx 1 - \tfrac{1}{24} \, q^2 L^2 \cos^2(\theta - \phi),
   \qquad
   q(r) = \frac{k r}{\sqrt{r^2 + z_p^2}},

at the distance :math:`r` from the center and the polar angle :math:`\theta`,
where :math:`k` is the wavenumber of the light in the medium.  ``MotionBlur``
fits :math:`L`, :math:`\phi`, the center and a slight ellipticity of the rings
to the pixels of the hologram.  The profile of the rings is free, which is why
the properties of the particle are not needed.

Dixon, Cheong and Grier [1]_ describe the loss of contrast with an empirical
law, :math:`1 - (v/v_0) \cos^2(\cdot)`, and obtain the speed from two angular
moments of the image.  The scale :math:`v_0` is adjusted for each kind of
particle and exposure time.  ``MotionBlur`` differs in these respects:

* The scale follows from the wavelength, the size of a pixel and the height of
  the particle, so there is nothing to adjust.
* The effect of a small displacement is proportional to its square.  The
  results are therefore given as :math:`L^2 \cos 2 \phi` (``blur_c``) and
  :math:`L^2 \sin 2 \phi` (``blur_s``), whose errors average to zero.
* The center is fitted together with the motion, because an error of the center
  also weakens the rings.

Limitations
-----------

* The displacement must be smaller than the spacing of the outermost rings that
  are used.  Beyond this, the measured displacement is too large.  Reduce
  ``rings`` to extend the range, or shorten the exposure.
* Small displacements are hard to see, because the effect grows as their
  square.  ``combine`` helps.
* Motion toward or away from the camera weakens the rings equally in all
  directions, and is not measured.
* The path is taken to be straight, and the speed constant.
* Light that is linearly polarized weakens the rings slightly along the
  polarization, so a particle that stands still seems to move by about a third
  of a wavelength.
* A particle that is not a sphere, or a neighbor that was not detected, can look
  like motion.

Other methods
-------------

``MotionBlur`` suits displacements of a few pixels.  For other situations, see:

* Lebrun *et al.* [2]_ record long exposures, in which a particle leaves a
  trace, and reconstruct its path in three dimensions.
* Latychevskaia and Fink [3]_ remove a known blurring from a hologram by
  deconvolution.
* Lei *et al.* [4]_ flash the laser several times during one exposure, which
  gives the velocity and the acceleration.
* Huang *et al.* [5]_ restore blurred holograms with a neural network that is
  guided by an event camera.

References
----------

.. [1] \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic particle-streak
   velocimetry," *Optics Express* **19**, 4393-4398 (2011).
   `doi:10.1364/OE.19.004393 <https://doi.org/10.1364/OE.19.004393>`__
.. [2] \D. Lebrun, L. Méès, D. Fréchou, S. Coëtmellec, M. Brunel and D. Allano,
   "Long time exposure digital in-line holography for 3-D particle
   trajectography," *Optics Express* **21**, 23522 (2013).
   `doi:10.1364/OE.21.023522 <https://doi.org/10.1364/OE.21.023522>`__
.. [3] \T. Latychevskaia and H.-W. Fink, "Resolution enhancement in in-line
   holography by numerical compensation of vibrations," *Optics Express* **25**,
   20109 (2017).
   `doi:10.1364/OE.25.020109 <https://doi.org/10.1364/OE.25.020109>`__
.. [4] \Y. Lei *et al.*, "Dynamic measurement of flowing microparticles in
   microfluidics using pulsed modulated digital holographic microscopy,"
   *Photonics* **12**, 411 (2025).
   `doi:10.3390/photonics12050411
   <https://doi.org/10.3390/photonics12050411>`__
.. [5] \D. Huang, J. Xu, H. Luo, T. Wei and J. Tian, "Event-guided microfluidic
   hologram deblurring via spatial-frequency learning," *Optics Express*
   **33**, 53726-53742 (2025).
   `doi:10.1364/OE.581633 <https://doi.org/10.1364/OE.581633>`__
