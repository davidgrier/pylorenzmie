Quickstart
==========

This page computes the hologram of a sphere, fits a recorded one, and then
analyzes a whole image.  The images in the examples, ``crop.png`` and
``image.png``, stand for your own.  To try the package without writing code,
start with :doc:`lmtool`.

Installation
------------

Install from PyPI::

    pip install pylorenzmie

Optional accelerated calculators are installed as extras::

    pip install pylorenzmie[numba]   # fast CPU calculator, recommended
    pip install pylorenzmie[torch]   # GPU: CUDA, ROCm, Intel, or Apple Metal
    pip install pylorenzmie[gpu]     # GPU: CuPy for CUDA 13
    pip install pylorenzmie[gpu12]   # GPU: CuPy for CUDA 12
    pip install pylorenzmie[jax]     # JAX, with automatic differentiation

Extras can be combined, as in ``pip install pylorenzmie[numba,torch]``.
See `Speed: the Numba backend and threads`_ below for what each one buys.

The interactive GUI tool (:doc:`lmtool`) needs a Qt binding, which is not
installed by default. Install one with ``pip install pylorenzmie[pyqt6]``
(PyQt6 and PyTables, which saves results as HDF5; ``[pyqt5]`` uses PyQt5
instead, and ``[pyside6]``, with PySide6, is experimental), and launch the
tool with::

    lmtool

Computing a hologram
--------------------

.. code-block:: python

   from pylorenzmie.theory import LorenzMie, Sphere, Instrument
   import matplotlib.pyplot as plt

   # Describe the microscope
   instrument = Instrument()
   instrument.wavelength = 0.447      # vacuum wavelength [μm]
   instrument.magnification = 0.048   # image scale [μm/pixel]
   instrument.n_m = 1.340             # medium refractive index

   # Describe the particle
   particle = Sphere()
   particle.a_p = 0.75    # radius [μm]
   particle.n_p = 1.45    # refractive index
   particle.r_p = [100, 100, 200]   # position [pixels]

   # Compute hologram on a 201x201 grid
   model = LorenzMie(instrument=instrument)
   model.coordinates = model.meshgrid((201, 201))
   model.particle = particle
   hologram = model.hologram().reshape(201, 201)

   plt.imshow(hologram, cmap='gray')
   plt.show()

Fitting a hologram
------------------

.. code-block:: python

   from pylorenzmie.analysis import Feature, Hologram
   from pylorenzmie.theory import LorenzMie
   from pylorenzmie.utilities import imread

   # Load and normalize a hologram (divide by background level)
   data = imread('crop.png').astype(float)
   data /= data.mean()

   # Set up the model
   model = LorenzMie()
   model.instrument.wavelength = 0.447
   model.instrument.magnification = 0.048
   model.instrument.n_m = 1.340
   model.particle.r_p = [data.shape[1]//2, data.shape[0]//2, 330.]
   model.particle.a_p = 1.0
   model.particle.n_p = 1.45

   # Optimize
   feature = Feature(Hologram(data), model=model)
   result = feature.optimize()
   print(result)    # fitted values, uncertainties and goodness of fit

The starting values here were written by hand.  To search for them instead,
call ``feature.estimate()`` before ``feature.optimize()``, and say what is
known about the sample:

.. code-block:: python

   feature.estimator.bounds = {'z_p': (50, 1000),     # height [pixels]
                               'a_p': (0.25, 3.),     # radius [μm]
                               'n_p': (1.35, 1.8)}    # refractive index
   feature.estimate()
   result = feature.optimize()

The search is random, and without bounds it covers radii from 0.25 to 5 μm and
indexes from 1.3 to 2.7, so a larger sphere or a bubble needs bounds.  A wide
search sometimes ends at a particle that is nothing like
the real one.  Such a fit has a reduced chi-squared (``redchi``) several times
that of the others.

Choosing how to fit
~~~~~~~~~~~~~~~~~~~

The optimizer of a feature, ``feature.optimizer``, does least squares with the
Levenberg-Marquardt algorithm.  Three settings change that; set them before
calling ``feature.optimize()``.

A robust fit limits the influence of pixels that the model does not explain,
such as dust or the fringes of a neighbor:

.. code-block:: python

   feature.optimizer.robust = True

Bounds keep the parameters within limits, with positions in pixels and the
radius in micrometers.  The starting values must lie within them:

.. code-block:: python

   feature.optimizer.bounds = {'a_p': (0.5, 2.), 'n_p': (1.38, 1.7)}

The method ``'broyden'`` updates the Jacobian instead of computing it at
every step.  It is a little more reliable than the default in double
precision, at about the same cost, and takes neither a robust loss nor
bounds:

.. code-block:: python

   feature.optimizer.settings['method'] = 'broyden'

Fitting on a GPU
~~~~~~~~~~~~~~~~

A feature whose model is a GPU calculator (see
`Speed: the Numba backend and threads`_) gets the optimizer of that GPU,
:class:`~pylorenzmie.analysis.torchOptimizer.torchOptimizer` or
:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer`, and nothing else
changes:

.. code-block:: python

   from pylorenzmie.theory.torchLorenzMie import torchLorenzMie

   model = torchLorenzMie()
   model.instrument.wavelength = 0.447
   model.instrument.magnification = 0.048
   model.instrument.n_m = 1.340
   model.particle.r_p = [data.shape[1]//2, data.shape[0]//2, 330.]
   model.particle.a_p = 1.0
   model.particle.n_p = 1.45

   feature = Feature(Hologram(data), model=model)
   result = feature.optimize()
   print(feature.optimizer.solver)      # what the fit ran on

A fit of 20,000 pixels or more (``auto_threshold`` of the optimizer) runs on
the GPU as a whole, where it is several times faster than with the solver of
scipy.  A smaller fit gains nothing from that, and uses scipy.  So does one
with settings that the GPU solver does not take: bounds, or a loss other than
least squares and Cauchy.  To choose yourself, set
``optimizer.settings['method']`` to ``'device'``, or to a method of scipy.

See :class:`~pylorenzmie.analysis.Optimizer.Optimizer` for all of the
settings.

Starting values and large spheres
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fit improves the starting values; it does not search.  The hologram of a
sphere of a few micrometers has ripples in its dependence on the radius and
the index, and a fit that starts in the wrong ripple ends in a local minimum,
with a reduced chi-squared (``redchi``) well above 1.  Starting values within
2% are close enough for a radius of 1 μm or less.  For 2 μm they lead to the
right fit about half of the time, and for 3 μm hardly ever: the radius must
then be known to about 0.3%.  The estimators of ``pylorenzmie.analysis`` do
not reliably start that close.  Check ``redchi`` of a fit of a large sphere,
and do not trust its uncertainties when ``redchi`` is far above 1.

Analyzing a full frame
----------------------

.. code-block:: python

   from pylorenzmie.analysis import Frame
   from pylorenzmie.utilities import imread

   frame = Frame()
   data = imread('image.png').astype(float)
   data /= data.mean()
   results = frame.analyze(data)
   print(results)   # pandas.DataFrame with one row per particle

The bounds of the search matter here too.  Take the steps one at a time to set
them:

.. code-block:: python

   frame.data = data
   frame.detect()
   for feature in frame.features:
       feature.estimator.bounds = {'z_p': (50, 1000),
                                   'a_p': (0.25, 3.),
                                   'n_p': (1.35, 1.8)}
   frame.estimate()
   results = frame.optimize()

Each particle that is detected is fitted on its own, even if its pattern
overlaps another's.  Two particles too close to be told apart can be fitted
as a pair instead: ``Frame(split_redchi=2.0)`` refits a particle that one
sphere explains poorly, and ``Frame(pairs=True)`` fits two detections with
overlapping boxes together.  Check what a pair fit returns, since a lower
reduced chi-squared does not make it physical.

.. _finding-particles-with-catch:

Finding particles with CATCH
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`CATCH <https://github.com/laltman2/CATCH>`_ uses neural networks to find
holograms and to estimate each particle's height, radius and refractive index.
It is optional, needs PyTorch, and is installed from its repository (the
package ``CATCH`` of PyPI is something else)::

    pip install git+https://github.com/laltman2/CATCH.git

A :class:`~pylorenzmie.analysis.CATCHAnalyzer.CATCHAnalyzer` is the localizer
of a frame:

.. code-block:: python

   from pylorenzmie.analysis import CATCHAnalyzer, Frame
   from pylorenzmie.theory import Instrument

   instrument = Instrument()
   instrument.wavelength = 0.447
   instrument.magnification = 0.048
   instrument.n_m = 1.340

   catch = CATCHAnalyzer(instrument)
   frame = Frame(localizer=catch)     # shares the instrument of catch
   results = frame.analyze(data)      # data: a normalized hologram

CATCH runs once for the whole frame.  The box of each particle, which holds
the pixels of its fit, reaches the 10th bright ring of its hologram, or stops
where the rings fade into the noise: at the outermost fringe of the azimuthal
average that is at least three times as high as the pixel noise, though not
short of the 5th ring.  The settings ``rings``, ``cutoff`` and ``min_rings``
of the analyzer change these limits, and ``cutoff=0`` always takes ``rings``.
Each fit starts from CATCH's estimates, so there is no search and there are no
ranges of parameters to choose.  The fits are robust unless
``Frame(robust=False)`` asks for least squares, and the results have two more
columns: the ``confidence`` of each detection and its ``quality``, which is
empty or says why not to trust the particle.  A particle for which CATCH has
no estimate keeps its row, with empty values and ``success`` False.  Pass the
saturated pixels of the image, if there are any, as
``frame.analyze(data, saturated=saturated)``.  For many frames,
``CATCHAnalyzer(instrument, compile=True)`` finds particles faster after the
first frame, though the fits take most of the time of a frame.

If the microscope has spherical aberration, ``catch.calibrate(images)``
measures it from the particles in several normalized holograms.  Give its
``spherical`` to the analyzer, ``CATCHAnalyzer(instrument, spherical=...)``, and
to the model of the fits, whose coefficient is its own.

The networks were trained for a range of pixel sizes, measured in wavelengths
in the medium; ``found.attrs['warning']`` of ``catch.localize(data)`` says if
yours is outside it.  A frame with ``split_redchi`` is fitted by least
squares, because a robust fit's reduced chi-squared cannot be compared with
that threshold.

.. note::

   The global search that starts each fit runs in a single process by
   default, which is fastest with the Numba calculator. For the NumPy
   calculator and large crops it can use a pool of worker processes, with
   ``feature.estimator.settings['workers'] = -1`` for each feature (after
   ``frame.detect()``). On macOS and Windows, Python starts each worker by
   importing your script again, so a script that uses the pool must be
   protected by ``if __name__ == '__main__':``.

Speed: the Numba backend and threads
------------------------------------

If Numba is installed (``pip install pylorenzmie[numba]``),
:class:`~pylorenzmie.theory.numbaLorenzMie` evaluates the Lorenz-Mie
field one point at a time on all CPU threads: about 4 times faster than
the NumPy calculator on one thread, and 10 to 20 times faster on a
ten-core machine.  It is what ``from pylorenzmie.theory import
LorenzMie`` returns when Numba works; otherwise you get the NumPy
calculator, which needs no extra packages.  Numba also compiles the
recurrences of the Mie coefficients, which a global search evaluates for
every candidate.

The GPU calculators are never chosen automatically, because they pay off
for large images, not for the small masked fits that are typical:

* :class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie` runs on CUDA GPUs
  (Triton) and on Apple GPUs (Metal, through PyTorch's MPS back end), in single
  precision.
* :class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie` needs a CUDA GPU.
  It works in single precision too, unless it is given
  ``double_precision=True``, which is slower.
* :class:`~pylorenzmie.theory.jaxLorenzMie.jaxLorenzMie` has an analytical
  Jacobian, and is slower than Numba on a processor.

A fit of a few thousand pixels takes about as long on a GPU as with Numba, and
one of 100,000 pixels or more is several times faster.  How much depends on
the hardware: ``python tools/benchmark_fits.py``, in the repository, times
each backend and solver on your own machine and says how well their fits
agree.  Single precision is enough for a fit (see :doc:`architecture`).

To use one, set the environment variable ``PYLORENZMIE_BACKEND`` to
``numpy``, ``numba``, ``torch``, ``jax`` or ``cupy`` (an unavailable choice
raises ``ImportError``), or import the class from its module, for example
``from pylorenzmie.theory.torchLorenzMie import torchLorenzMie``.

The threads are on by default because the points of a hologram are
independent.  Turn them off when your own code is already parallel,
because the two levels of parallelism then compete for the same cores:

.. code-block:: python

   from pylorenzmie.theory.numbaLorenzMie import numbaLorenzMie

   numbaLorenzMie.parallel = False      # all models
   model = numbaLorenzMie()
   model.parallel = False               # this model only

   # or share the cores among your worker processes
   import numba
   numba.set_num_threads(2)

The cases to look for are worker pools (``multiprocessing``, ``joblib``,
``concurrent.futures``) with a worker per core, and calls from inside
another Numba parallel function, which Numba does not support.  Set the
``NUMBA_NUM_THREADS`` environment variable before importing Numba to
limit the number of threads for the whole program.  See the
:class:`~pylorenzmie.theory.numbaLorenzMie` documentation for details.
