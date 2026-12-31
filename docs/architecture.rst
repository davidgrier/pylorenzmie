Architecture
============

This page is for people who want to change or extend pylorenzmie.  It says what
the parts are, and how they work together.  To use the package, start with
:doc:`quickstart`.

pylorenzmie computes holograms of colloidal particles with Lorenz-Mie theory
and fits them to recorded holograms.  The pipeline is

**coordinates** → **compute a hologram** → **detect features** →
**estimate parameters** → **optimize the fit**

and the packages follow it.

.. code-block:: text

   utilities     Normalizer, VMedian      raw image -> normalized hologram
        |
   analysis      Frame -> Localizer       find the particles, crop a box each
                 Feature                  one particle: Hologram + model
                   |- Estimator           starting values
                   '- Optimizer           least-squares fit
        |
   theory        LorenzMie (+ backends)   field and hologram of the particles
                 Particle, Sphere, ...    what scatters
                 Instrument               how it is observed
        |
   lib           LMObject, meshgrid, ...  shared base classes and tools

``reconstruction`` stands beside the pipeline.  It refocuses holograms without
a model of what is in them, and depends on ``theory`` only for the instrument.
``lmtool`` and ``ecolitool`` are the graphical applications on top of all of
them.

The base class
--------------

:class:`~pylorenzmie.lib.LMObject.LMObject` is the base of every major class.
It defines the **properties protocol**: the ``properties`` dictionary of an
object holds its adjustable numerical parameters.  It serves for
serialization (``to_json``, ``to_pandas``) and for fitting: an
:class:`~pylorenzmie.analysis.Optimizer.Optimizer` fits the entries of the
model's ``properties`` that are not listed in its ``fixed`` list, and sets them
through the same dictionary.  A parameter that is not in ``properties`` can
never be fitted, which is how, for example, the members of a
:class:`~pylorenzmie.theory.Cluster.Cluster` are kept out of a fit.

Theory
------

A calculator, :class:`~pylorenzmie.theory.LorenzMie.LorenzMie` or one of its
subclasses, holds the pixel ``coordinates``, a ``particle`` (a particle, or a
list or cluster of them) and an ``instrument``.  ``field()`` returns the
scattered field and ``hologram()`` the normalized intensity.  The particle
supplies the Mie coefficients through ``ab()``; the calculator turns them
into a field by summing the partial waves at every pixel, which is the
expensive step and the part that the accelerated calculators replace.  The
coefficients themselves are cheap (10 to 20 microseconds, compiled by Numba
when it is installed), but a global search computes them for every
candidate.

The calculators are interchangeable.  Their class attribute ``method``
('numpy', 'numba numpy', 'torch numpy', ...) names them, and an optimizer
checks that its own ``method`` is part of the model's.
:func:`~pylorenzmie.theory.Aberrated.Aberrated` wraps any calculator with the
aberrations of the microscope as phase factors, and
:func:`~pylorenzmie.theory.Distorted.Distorted` applies them as the exact
distortions of the operator formalism (NumPy and Numba calculators).  Which
calculator ``pylorenzmie.theory`` exports as ``LorenzMie`` is decided when the
package is imported; see :doc:`api/theory`.

A :class:`~pylorenzmie.theory.Spherocylinder.Spherocylinder`, the model of a
rod-like cell, has no Mie coefficients.  It has a calculator of its own,
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie`, which needs
Numba.

Single precision
~~~~~~~~~~~~~~~~

The NumPy, Numba and JAX calculators work in double precision.  The Torch
calculator works in single precision, which is native on consumer GPUs and
the only precision of Apple's; the CuPy calculator works in single precision
unless it is given ``double_precision=True``.  Two choices keep the
partial-wave sum accurate in single precision:

* The recurrence of the Riccati-Bessel functions starts from
  :math:`\xi_{-1} = 1` and :math:`\xi_0 = -i`, with the factor
  :math:`e^{ikr}` taken out, and the rest of the phase is formed as
  :math:`k\rho^2 / (r + |z|)` without the cancellation of two large numbers.
  The sine of an argument of hundreds of radians would carry an error of
  1e-4.
* The angular functions are recurred on :math:`u = 1 - \cos\theta` and on
  :math:`d_n = \pi_n - \pi_{n-1}`.  Near the axis :math:`\cos\theta`
  rounds to a single-precision number that has lost the angle, and the
  recurrence amplifies the error over the many orders of a large sphere.

The Metal, Triton and CuPy kernels all make these two choices.  The error of
a hologram is then far below the noise of a camera: typically less than 1e-5
for radii of 0.5 to 5 μm at heights of 100 to 700 pixels, and 3e-3 at worst.
It grows as the sphere approaches the focal plane.
``test_single_precision_is_accurate`` in ``tests/test_torchlorenzmie.py``
checks it.

Analysis
--------

A :class:`~pylorenzmie.analysis.Hologram.Hologram` is a normalized image
together with the position of its corner in the full frame, so a crop knows
where it came from.  A :class:`~pylorenzmie.analysis.Feature.Feature` is a
hologram of one particle with a model, an estimator and an optimizer, and
a :class:`~pylorenzmie.analysis.Frame.Frame` is the whole camera image with a
localizer that creates a feature for every particle it finds.  The steps of a
frame (``detect``, ``estimate``, ``optimize``) can be run one at a time, which
is how an estimator or an optimizer is adjusted for a particular sample.

Five estimators produce starting values for spheres:
:class:`~pylorenzmie.analysis.Estimator.Estimator` (from the fringes),
:class:`~pylorenzmie.analysis.DEEstimator.DEEstimator` (global search),
:class:`~pylorenzmie.analysis.RadialEstimator.RadialEstimator` (global search
on the radial profile),
:class:`~pylorenzmie.analysis.PairEstimator.PairEstimator` (global search for
two spheres) and
:class:`~pylorenzmie.analysis.MLPEstimator.MLPEstimator` (a trained network).
:class:`~pylorenzmie.analysis.Mask.Mask` selects the pixels that a fit uses.

Rod-like cells have a pipeline of their own.
:class:`~pylorenzmie.analysis.FastCapsuleEstimator.FastCapsuleEstimator` starts
from a reconstruction and fits a cell that scatters weakly in a fraction of a
second, and :class:`~pylorenzmie.analysis.CellAnalyzer.CellAnalyzer` uses it for
every cell in a movie.
:class:`~pylorenzmie.analysis.CapsuleEstimator.CapsuleEstimator` and
:class:`~pylorenzmie.analysis.CapsuleTracker.CapsuleTracker` do the same with
the full model, and take much longer.

:class:`~pylorenzmie.analysis.MotionBlur.MotionBlur` is apart from the
pipeline.  It measures how far a particle moved during the exposure, and needs
only its position and no model of its scattering (see :doc:`motionblur`).

A :class:`~pylorenzmie.analysis.CATCHAnalyzer.CATCHAnalyzer`, which needs the
optional package CATCH, does the first two steps at once: it finds the
particles of a frame and estimates them (see
:ref:`finding-particles-with-catch`).  A frame starts each fit from the
estimates of any localizer whose table has ``z_p``, ``a_p`` and ``n_p``,
unless it is given an estimator.

The global searches take ``bounds``, a range for each parameter in the units
of the parameter, with ``z_p`` in pixels.  Without bounds they search 1 to
200 micrometers in height, converted to pixels with the magnification of the
instrument (:func:`~pylorenzmie.analysis.DEEstimator.default_bounds`), so a
change of camera does not move the search; bounds that narrow it to what is
known about the sample make a search faster and less likely to settle on an
unphysical solution.  A ``seed`` makes an estimate reproducible.

Layout of the repository
------------------------

======================  ====================================================
``lib/``                ``LMObject``, ``meshgrid``, azimuthal statistics, the
                        circle transform, type aliases
``theory/``             particles, the instrument, the calculators
``analysis/``           holograms, features, frames, estimators, the optimizer
``reconstruction/``     refocusing and deconvolution, without a model
``utilities/``          normalization, running median, example holograms
``lmtool/``             the graphical application for spheres
``ecolitool/``          the graphical application for rod-like cells
``tools/``              scripts that make files of the package, and benchmarks
``tests/``              unit tests
``docs/``               these pages, the notebooks and the tutorial images
======================  ====================================================

The packages are installed as ``pylorenzmie.lib``, ``pylorenzmie.theory`` and
so on.
