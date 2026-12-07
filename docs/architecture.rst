Architecture
============

pylorenzmie computes holograms of colloidal particles with Lorenz-Mie theory
and fits recorded holograms to them.  The pipeline is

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

``lmtool`` is a graphical application on top of all of them.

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
distortions of the operator formalism (NumPy and Numba calculators).  Which calculator ``pylorenzmie.theory``
exports as ``LorenzMie`` is decided when the package is imported; see the
theory page of the API reference.

Single precision
~~~~~~~~~~~~~~~~

The NumPy, Numba and JAX calculators work in double precision.  The Torch
calculator works in single precision, which is native on consumer GPUs and
the only precision of Apple's; the CuPy calculator works in double precision
unless it is given ``double_precision=False``.  Two choices keep the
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
  This was the dominant error for spheres of 2 um and more.  Recurring on a
  difference to avoid cancellation at small angles is an old idea in Mie
  codes; the new part is its use in single precision for the field of a
  hologram.

The Triton kernels (CUDA) and the CuPy kernel make the same two choices.  Against the
double-precision Numba calculator, the
error of a hologram is 3e-6 in the median and 1e-3 at worst (a sphere
nearly touching the focal plane) for radii of 0.5 to 5 um at heights of 100
to 700 pixels; for a sphere of 5 um at 400 pixels it is 1e-4, where it was
3e-2.  On a CUDA GPU the median of the worst error is 7e-6 and the worst is
3e-3.  The error grows as the sphere approaches the focal plane.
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

Five estimators produce starting values:
:class:`~pylorenzmie.analysis.Estimator.Estimator` (from the fringes),
:class:`~pylorenzmie.analysis.DEEstimator.DEEstimator` (global search),
:class:`~pylorenzmie.analysis.RadialEstimator.RadialEstimator` (global search
on the radial profile) and
:class:`~pylorenzmie.analysis.PairEstimator.PairEstimator` (global search for
two spheres) and
:class:`~pylorenzmie.analysis.MLPEstimator.MLPEstimator` (a trained network).
:class:`~pylorenzmie.analysis.Mask.Mask` selects the pixels that a fit uses.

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
``utilities/``          normalization, running median, example holograms
``lmtool/``             the graphical application
``tests/``              unit tests
``docs/``               these pages, the notebooks and the tutorial images
======================  ====================================================

The packages are installed as ``pylorenzmie.lib``, ``pylorenzmie.theory`` and
so on.
