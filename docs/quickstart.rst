Quickstart
==========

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
(PyQt6 and PyTables, which saves results as HDF5; ``[pyqt5]`` and
``[pyside6]`` use PyQt5 and PySide6 instead), and launch the tool with::

    lmtool

Computing a hologram
--------------------

.. code-block:: python

   from pylorenzmie.theory import LorenzMie, Sphere, Instrument
   import matplotlib.pyplot as plt

   # Describe the microscope
   instrument = Instrument()
   instrument.wavelength = 0.447      # vacuum wavelength [um]
   instrument.magnification = 0.048   # image scale [um/pixel]
   instrument.n_m = 1.340             # medium refractive index

   # Describe the particle
   particle = Sphere()
   particle.a_p = 0.75    # radius [um]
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

With a CuPy calculator and
:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer` (which a ``Feature``
does not choose: use it as below) the method ``'device'`` runs the whole fit
on the GPU, and only the normal equations of a few parameters come back.  On a
TITAN RTX it fits a whole image of 40,000 pixels in 25 ms, of 260,000 in 54 ms
and of a megapixel in 0.18 s (the robust loss takes 44, 96 and 260 ms).  That
is 2 to 5 times faster than the same optimizer with the solver of scipy (3.5 to
7.7 times for the robust loss) and 10 to 22 times faster than Numba, but no
faster for 10,000 pixels or fewer.
It does least squares and the robust Cauchy loss, with the same
uncertainties, and takes neither bounds nor the other settings of scipy:

.. code-block:: python

   from pylorenzmie.analysis.cupyOptimizer import cupyOptimizer
   from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie

   model = cupyLorenzMie()
   model.particle.r_p = [data.shape[1]//2, data.shape[0]//2, 330.]
   model.particle.a_p = 1.0
   model.particle.n_p = 1.45
   optimizer = cupyOptimizer(model=model)
   optimizer.settings['method'] = 'device'
   result = optimizer.optimize(Hologram(data))

The same method is in
:class:`~pylorenzmie.analysis.torchOptimizer.torchOptimizer`, for the
:class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie` calculator on CUDA
and Apple GPUs (untested on Intel).  Import it from its module, because
``pylorenzmie.analysis`` does not load torch.  On a TITAN RTX it is 4 to 6
times faster than the same optimizer with the solver of scipy for 40,000 pixels
or more (9 times for the robust loss), 7 to 23 times faster than Numba (11 to
23 for the robust loss), and no faster for 10,000 pixels or fewer.  Its
uncertainties come from a Jacobian by central differences in single
precision, and agree with those of the double-precision fit to 0.4%.  On an
Apple M1 Pro (Metal, sums in single precision) a whole image of 40,000 pixels
takes 17 ms and of 640,000 pixels 89 ms, 3 times faster than the solver of
scipy at the larger size and 100 times faster than Numba, with parameters
within 0.1 sigma of Numba's and uncertainties within 1.4% (forward
differences; no faster than scipy below about 10,000 pixels):

.. code-block:: python

   from pylorenzmie.analysis.torchOptimizer import torchOptimizer
   from pylorenzmie.theory.torchLorenzMie import torchLorenzMie

   model = torchLorenzMie()
   optimizer = torchOptimizer(model=model)
   optimizer.settings['method'] = 'device'

The default method of these optimizers is ``'auto'``, which chooses for each
fit: the device solver for at least ``auto_threshold`` pixels (20,000) when
the settings have nothing that it refuses (bounds, a loss other than least
squares and Cauchy, other settings of scipy), and the solver of scipy
otherwise (``'lm'``, or ``'trf'`` for a robust loss or bounds).  The
attribute ``solver`` of the optimizer says which one the last fit used.
:meth:`Optimizer.for_model() <pylorenzmie.analysis.Optimizer.Optimizer.for_model>`
returns the optimizer that goes with a model, and ``Feature`` and ``Frame`` use it.

See :class:`~pylorenzmie.analysis.Optimizer.Optimizer` for all of the
settings.

Starting values and large spheres
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fit improves the starting values; it does not search.  The hologram of a
sphere of a few micrometers has ripples in its dependence on the radius and
the index, and a fit that starts in the wrong ripple ends in a local minimum,
with a reduced chi-squared (``redchi``) well above 1.  On simulated holograms
of 201 by 201 pixels with 2% noise, starting values that were 2% off led to
the right fit every time for a radius of 1 um or less, in half of the fits
for 2 um, and almost never for 3 um, whose basin of attraction is about 0.3%
of the radius wide.  The estimators of ``pylorenzmie.analysis`` do not always
start close enough either: ``Estimator`` started none of the fits of 2 and
3 um spheres in the basin, and ``RadialEstimator`` 3 of 8 and none.  Check
``redchi`` of a fit of a large sphere, and do not trust its uncertainties
when ``redchi`` is far above 1.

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
``CATCHAnalyzer(instrument, compile=True)`` found particles about twice as
fast after the first frame on an Apple GPU, though the fits take most of the
time of a frame.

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
for large images, not for the small masked fits that are typical.
:class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie` runs on CUDA GPUs
(Triton) and on Apple GPUs (Metal, through PyTorch's MPS back end) in single
precision; on an Apple M1 Pro it fits a particle in an image of 25,000 or more
pixels two to three times faster than Numba does, and takes about as long
for a masked fit of a few thousand pixels.  CuPy needs a CUDA GPU.
On a TITAN RTX (Intel i7-6700K, 8 threads; torch 2.15, Triton 3.9, CuPy
14.2 for CUDA 13, driver 595, CUDA 13.2), a fit of one sphere to a whole
image takes the same time with CuPy, Torch and Numba at 4,000 pixels
(20 to 30 ms), and is faster on the GPU as the image grows: CuPy takes 84
ms at 90,000 pixels (Numba 350 ms) and 0.94 s at a megapixel (Numba 3.6
s).  Torch takes 165 ms and 1.1 s.  CuPy in double precision
(``double_precision=True``) computes a hologram of a megapixel in 15 ms,
nine times longer than in single precision (1.6 ms), but a fit takes only
1.2 to 1.7 times longer (145 ms at 90,000 pixels, 1.1 s at a megapixel),
and it is still 3 times faster than Numba at a megapixel.  The
single-precision holograms of CuPy and Torch agree with the double-precision
ones to 2e-6 or better (NumPy, Numba and JAX work in double precision).
JAX is slower than Numba.
``tools/benchmark_fits.py`` in the repository times these fits on your own
machine (``python tools/benchmark_fits.py``): it prints the versions of the
libraries, the time of each backend and solver at each image size, and how
well the fits agree.  The times above depend on the hardware.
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
