# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Development environment

Keep the virtual environment **outside the repository**, for example in
`~/python/venvs/pylorenzmie`. A venv inside the tree is swept by bulk edits
(`grep -r`, `sed`, `find`), which once rewrote a line of llvmlite inside one,
and `git clean -xdf` deletes it. Recreate it rather than move it, since venvs
contain absolute paths:

```bash
python3 -m venv ~/python/venvs/pylorenzmie
~/python/venvs/pylorenzmie/bin/pip install -e ".[dev,numba,docs]"
~/python/venvs/pylorenzmie/bin/python -m pytest
```

The `dev`, `numba` and `docs` extras are what development needs.  The `torch`,
`jax` and `gpu` extras are optional and not needed for the default test run; CI
installs `dev,numba` (and `dev` alone on one Python version), and one job
installs the lowest version of every dependency that `pyproject.toml` allows
(`uv pip install --resolution lowest-direct`), so raise a minimum only when the
code needs it. To check the code without Numba, use a throwaway venv with `pip
install -e ".[dev]"`.

## Commands

```bash
# Install in editable mode with test dependencies
pip install -e ".[dev,numba,docs]"

# Run all tests (the default run leaves out the JAX tests;
# python -m pytest -o addopts= runs them too)
python -m pytest

# Run a single test file
python -m pytest tests/test_lorenzmie.py

# Run a single test
python -m pytest tests/test_lorenzmie.py::TestLorenzMie::test_hologram

# Run with coverage report
python -m pytest --cov=. --cov-report=term-missing

# Lint (a CI job; configured in pyproject.toml)
ruff check .

# Type-check (a CI job; configured in pyproject.toml)
pyright

# Build HTML documentation (output: docs/_build/html/index.html)
sphinx-build -b html docs docs/_build/html
```

**Before a commit:** `pre-commit install` (with `pip install pre-commit ruff`)
runs ruff and the style, import-order, docstring, import-cycle and packaging
tests, the checks that otherwise fail late in CI.

## Media files

Media files (PNG, JPG, GIF, AVI, MP4) belong under `docs/`.  Two kinds are
part of the package and stay where they are: the test images in
`utilities/data/` and `lmtool/splash.png` (`.gitignore` lets them through).
Do not commit others elsewhere.

Do not commit publishers' PDFs (papers, book chapters): the repository may not
hold the copyright.  Keep the ones that you read in `devel/` (for example
`devel/ecoli/references/`), which git ignores, and cite them in the docstrings
and the documentation.  `.gitignore` excludes `*.pdf` for that reason.

## Scratchpad directories

Any directory named `devel/` (at any depth) is a local scratchpad and is
ignored by git.  It exists only on the developer's machine and must never be
committed.  Scripts that make files shipped with the package, and that
someone must be able to run again, live in `tools/` instead (see its
`README.md`).

Each top-level directory has a short `README.md` that says what it is for;
update it when the role or contents of the directory change.

## Style

- Prefer single quotes over double quotes for strings, including docstrings.
- Maximum line length is 79 characters (PEP 8).
- Use American English spelling: *color*, *normalize*, *center*, *gray*,
  *behavior*.
- Layout of arguments, as in QVideo and QHOT.  In a definition, either
  everything fits on one line, or the parameters are aligned under the first,
  one to a line, with `self` or `cls` beside the first parameter.  In a call,
  either everything fits on one line, or the arguments are aligned under the
  first, one to a line, or they hang, one to a line with a trailing comma and
  the closing parenthesis on a line of its own (good for a call with
  keywords).  Never several arguments on a line of a wrapped list.
  `tests/test_style.py` enforces it.
- `ruff check .` (pyflakes, bugbear, the line length, single quotes, class
  attributes, quoted annotations, stale `noqa`, names that hide a builtin,
  parent imports and a few simplifications, configured in `pyproject.toml`)
  runs in CI as the `Lint` job: fix what it reports rather than silencing it.
  A `# noqa` says why.
- Annotations are not quoted; a module that needs a forward reference has
  `from __future__ import annotations` (ruff `UP037`).
- Every public class, function, method and property has a NumPy-style
  docstring.  Sphinx publishes only what has one, and
  `tests/test_docstrings.py` fails when one is missing (an override inherits
  the docstring of the method it overrides; a module that needs an optional
  library that is not installed is skipped).
- A backend or a wrapper does not probe a calculator with `hasattr`,
  `getattr(self, 'name', default)` or a test of the name of the backend:
  `LorenzMie` declares the attribute, with its default, and a subclass
  overrides it (`fork_safe`, `parallel`, `parallel_threshold`, `jac_params`,
  `diff_steps`, `piston`, `_aberration`).
- A parent package is never imported with dots (`from pylorenzmie.lib import
  LMObject`, not `from ..lib import LMObject`; ruff `TID252`).
  `tests/test_import_cycles.py` imports every module of every package first
  in an interpreter of its own (a module that needs an optional library that
  is not installed is skipped).  The order of the imports within a module is
  not checked.
- `pyproject.toml` lists every package; `tests/test_packaging.py` checks the
  list, because a package that is missing from it works in a checkout and is
  absent from the wheel.
- `pyright` checks everything but the backends that need Torch, Triton, JAX
  or CuPy (CI installs Numba and PyQt6 only).  Run it in an environment with
  exactly one Qt binding, PyQt6 (the code needs 6.12.0 or later, and
  pyright anything but 6.12.1, a release whose stubs type every `Signal(...)`
  as missing an argument; CI pins 6.12.2 for that job),
  because pyright reads the stubs of a second one.  Fix
  what it reports rather than silencing it; a `# pyright: ignore` says why.
  A model that can scatter from a list of particles has no position of its
  own, so code that reads or sets one asks `model.single()` (or
  `model.single(Sphere)`), which raises a `TypeError` for a list.
- Docstrings use NumPy style with `Parameters`, `Returns`, `Raises`, and
  `Notes` sections as appropriate.
- Default values and units always noted in the Parameters section.
- All lengths are in **micrometers (μm)** except pixel coordinates (pixels).

## Releasing

`pyproject.toml` is the single source of truth for the version number.
`__init__.py` and `docs/conf.py` read it via `importlib.metadata` — do not
duplicate the version string anywhere else.
`CITATION.cff` is auto-updated by CI (`.github/workflows/update-citation.yml`)
on tag push — **never edit `CITATION.cff` manually**.

Release steps:

1. Bump `version` in `pyproject.toml` only.
2. Commit and push, and wait for the `Tests` workflow to pass on every job
   that counts (`publish.yml` checks this, and releases nothing if the tests
   failed or never ran on the commit).  The `macOS` workflow is apart and
   does not hold up a release, because GitHub often has no macOS runner: run
   the tests on a Mac before tagging if it did not run.
3. Tag and push the tag:

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

The tag push triggers two CI workflows automatically:
- `publish.yml` builds the package, publishes to PyPI, and creates the
  GitHub Release (do not run `gh release create` manually).
- `update-citation.yml` updates `CITATION.cff` and commits it back.

4. Pull the commit that updates `CITATION.cff`, and reinstall the package in
   every environment that has it as an editable install (`pylorenzmie`,
   `catch` and `holo` in `~/python/venvs`).  The code there is already
   current, but `pip` records the version when it installs, so `lmtool` and
   `__version__` report the old one until then:

```bash
for v in pylorenzmie catch holo; do
    ~/python/venvs/$v/bin/python -m pip install --no-deps \
        -e ~/python/pylorenzmie
done
```

The GitHub Release event fires Zenodo's webhook and mints a version DOI.
`CITATION.cff` carries the project (concept) DOI, 10.5281/zenodo.20784723,
which always resolves to the latest version, so nothing needs updating after
a release.

## Qt bindings

`lmtool` imports Qt through `qtpy` (`Signal`, `Slot`, `from qtpy import uic`),
never from `pyqtgraph.Qt` or a binding.  PyQt6 and PyQt5 are supported and
tested in CI (`pip install pylorenzmie[pyqt6]` or `[pyqt5]`; `[gui]` is
`[pyqt6]`).  PySide6 (`[pyside6]`) is experimental: its CI job does not fail
the workflow, and a failure under it alone does not hold up work.  The
environment variable `QT_API` chooses among the bindings that are installed.
`pyqtgraph` is a core dependency.

* Import `qtpy` before `pyqtgraph` in every module, script and example:
  `qtpy` honors `QT_API`, but `pyqtgraph` chooses a binding of its own when
  it is imported first, and `qtpy` then follows it.  A test file that does
  not import `lmtool` first has `import qtpy` ahead of `from pyqtgraph import
  mkQApp`.  `tests/test_qtpy_first.py` checks the text of every source file.
* A widget does not redefine a signal of its base class: PySide6 does not
  allow it.  `DoubleSlider` catches the change of its value in
  `sliderChange`, and `DoubleSpinBox` listens to its line edit.
* A signal connects to a method with `@Slot`, not to a plain method or a
  lambda (`tests/test_slots.py`).  A slot that serves several senders asks
  `self.sender()`.
* There are no Qt properties (`Property`): a property is a Python `property`.
* The stubs of the bindings type many getters as returning `None`;
  `pylorenzmie.lmtool.required.required` says that Qt made the object.  The
  widgets that `uic.loadUi` makes are declared as annotations on the class,
  with the names and classes of the `.ui` file.

## Architecture

The package computes and fits holograms of colloidal particles using Lorenz-Mie
scattering theory. The pipeline flows:
**generate coordinates → compute hologram → detect features → estimate
parameters → optimize fit**.

### `lib/` — Base infrastructure

**`LMObject`** is the abstract base class for every major class in the package.
It provides:
- A `properties` dict interface (get/set) used for serialization and fitting.
  Subclasses override the `properties` getter using
  `@ParentClass.properties.getter`.  Only properties returned by `properties`
  are treated as adjustable parameters.  Setting a name that the object does
  not have raises a `ValueError` and sets nothing.
- JSON serialization (`to_json` / `from_json`).
- Pandas serialization (`to_pandas` / `from_pandas`).
- `meshgrid(shape, corner, flatten)` — generates pixel coordinate arrays of
  shape `(2, npts)` by default; pass `flatten=False` for `(2, ny, nx)`.

**`Azimuthal`** — module of functions (`avg`, `std`, `med`, `mad`) that compute
azimuthal statistics of 2-D images. They come from the `dgimage` package (the
image transformations that pylorenzmie shares with QVideo; edit them in its own
repository, not here): `lib/Azimuthal.py` only re-exports them.  Install
`dgimage` with `pip` (`pip install dgimage`, which `pip install -e .` does as a
dependency): an editable install (`pip install -e ~/python/dgimage`) works at
run time, but pyright cannot follow its import hook and reports `dgimage` as
unresolved.  To edit `dgimage` alongside, use `pip install -e ~/python/dgimage
--config-settings editable_mode=compat`. Decorated with `@azimuthaloperator` so
they accept `(data, center)` and handle coordinate generation internally.
Radial geometry is cached per `(shape, center)`; the sort that only `med` and
`mad` need is made lazily.

Other Python packages provide related functionality but do not substitute here:
- **pyFAI** — high-performance azimuthal integration for X-ray/neutron
  scattering; requires physical detector geometry and calibration, provides
  mean and variance only, no `med`/`mad`.
- **photutils** `RadialProfile` — concentric-annulus mean for astronomical
  point sources; no `std`, `med`, or `mad`.
- **scikit-image** `warp_polar` — remaps to polar coordinates (introduces
  interpolation); azimuthal mean requires a separate `.mean(axis=1)` step.
- **scipy.ndimage** — `ndimage.mean` matches `avg` but is marginally slower;
  `ndimage.median` is ~40% slower than the current loop-based `med`.

**`CircleTransform`** — ring-finding transform used by `Localizer` to detect
holographic ring patterns.  It comes from `dgimage` too
(`lib/CircleTransform.py` re-exports it, with the example).  The `Localizer`
uses the default, double precision transform; `dgimage` also offers
`dtype=np.float32` and `binning=n`, which trade accuracy for speed and are for
a live display, not for fits.

### `theory/` — Physical models

**`Instrument`** — dataclass with microscope parameters: `wavelength` (μm),
`magnification` (μm/pixel), `n_m` (medium refractive index), `noise`,
`polarization` (radians from the x axis of the camera toward y; 0 by default).
All appear in `properties` and are therefore adjustable during fitting.  Fields
are in the axes of the camera for every polarization: only the amplitudes and
the reference wave depend on it.  A calculator that does not support it calls
`_require_x_polarization()` (CuPy, Triton).  Code that takes a radial line for
the profile of a sphere takes it along the polarization.

**`Particle`** — abstract dataclass base for scatterers; holds 3D position
`r_p = [x_p, y_p, z_p]` and offset `r_0`. Implements `__len__`, `__iter__`,
`__next__`, and `__getitem__` so a single particle and a list behave uniformly
in `LorenzMie.field()`.

**`Sphere(Particle)`** — homogeneous sphere with `a_p` (radius, μm), `n_p`,
`k_p`. Computes Mie scattering coefficients `ab()` with the Wiscombe–Yang
truncation.  The recurrences are in `theory/_mie.py`, compiled by Numba when
it is installed and plain Python otherwise (the numbers are the same).  The
downward recurrence for the logarithmic derivative starts
`start_margin(nmax)` (`15 + 6 nmax^(1/3)`) orders above the last one that is
kept; a start at `nmax` itself left errors of 1e-4 to 100% for large spheres
of a high index (`jaxLorenzMie` has the same margin).

**`LayeredSphere(Sphere)`** — a sphere with one shell (`t_s`, `n_s`, `k_s`;
`a_p`, `n_p`, `k_p` are the core).  `theory/_mie.layered_ab` is Yang's
recursion in the logarithmic derivatives of `Ψ` and `ζ`; Bohren and Huffman's
formulas with `χ` divide by functions that have real zeros.  A calculator that
computes with `particle.ab` takes it; `jaxLorenzMie` computes a plain `Sphere`
only (`type(...) is Sphere`, not `isinstance`, because a subclass may have
coefficients that the kernel does not).  A thin shell fixes only
`t_s (n_s^2 - n_m^2)`: fit it with `n_s` fixed.

**`Cluster`, `Dimer`** — multi-sphere assemblies.

**`Spherocylinder(Particle)`** — a rod-like cell (E. coli): a cylinder with a
hemispherical cap at each end.  `a_p` (radius), `l_p` (straight length), `n_p`,
`k_p`, and the orientation `theta` (inclination from the imaging plane) and
`phi` (azimuth from the x axis of the camera); `length` is `l_p + 2 a_p`.  The
axis is a director (`u` and `-u` are the same), so `canonical(theta, phi)` puts
the angles in `theta` in [-pi/2, pi/2], `phi` in (-pi/2, pi/2].  It has no Mie
coefficients: `ab()` raises `TypeError`.

**`TMatrixLorenzMie(LorenzMie)`** — the calculator for a `Spherocylinder`
(`method = 'numpy capsule'`, Numba required, imported from its module and not
chosen by `PYLORENZMIE_BACKEND`).  `theory/_tmatrix.py` is the EBCM T-matrix of
an axisymmetric particle (only m >= 0 is computed; T(-m) follows by symmetry),
`theory/_capsulefield.py` the field kernel.  Double precision limits the size
parameter k r_max to about 36 (`max_size`): a longer cell raises
`ModelDomainError`, and so does a shape whose field does not converge with the
order (`accuracy` above `max_error`, 0.01; for some shapes from k r_max of 22,
a wrong hologram otherwise).  The T-matrix has about 5e-7 of rounding noise as
a function of the shape, so `diff_steps` are declared and larger than for a
sphere.  `nmax` is chosen by convergence of the field (`select_nmax`) and held
fixed by `fix_order()`.  The Bessel tables are serial on purpose: a `prange`
there aborted Numba when a fit thread and the preview ran together; launch
every parallel region under `numbaLorenzMie._PARALLEL_LOCK`.  `scattered_field`
interpolates the field, without `exp(ikr) / r`, from a Chebyshev grid unless
the particle is near the focal plane (`_order`).

**`AberratedTMatrixLorenzMie`** — `Aberrated(TMatrixLorenzMie)`, the model of
`ecolitool`.

**`LorenzMie(LMObject)`** — core scattering calculator (`method = 'numpy'`).
Takes `coordinates`, `particle`, and `instrument`; exposes `field()` and
`hologram()`. The class attribute `method` is used to match calculators with
compatible `Optimizer` instances.  Setting `properties` with a name that the
model does not have raises a `ValueError` and sets nothing.

`hologram()` and the loop over particles in `field()` are written once, in
`LorenzMie`.  A calculator provides `scattered_field()` (or `lorenzmie()`), and
may provide `_kernel_intensity()`, a kernel for the hologram of one particle
that forms no array of the field.  It is used only if no class in between
changes the field in another way (`_kernel_has_the_field`); the phase of
`Aberrated` is marked as one that the kernels apply.  `Distorted` changes only
`_displacements()` and the piston.  The GPU calculators add `device=True`.

**Accelerated subclasses** all inherit `LorenzMie` and override `_allocate()`
and `lorenzmie()`:
- `cupyLorenzMie` — CuPy (CUDA GPU), `method = 'cupy numpy'`; single
  precision by default, as accurate as the Torch kernels and about ten times
  faster on a TITAN RTX than double precision (`double_precision=True`);
  it declares `diff_steps` in single precision, like Torch
- `numbaLorenzMie` — Numba JIT, CPU; pointwise kernel, multi-threaded by
  default (`parallel = True`; fall back with `parallel = False` when the
  calling code is already parallel, see its docstring).  `_point` has the
  physics; one kernel writes the field, and another the hologram of a single
  particle, without an array of the field, with the phase of `Aberrated`
  (`_aberration_phase`; the mask of `Aberrated` is the reference)
- `torchLorenzMie` — GPU via PyTorch, `method = 'torch numpy'`: a Triton
  kernel on CUDA, a Metal kernel on Apple GPUs (MPS); single precision
  (hologram error below 1e-6 for a 0.5 um sphere and about 1e-4 for radii
  of a few um at heights above 200 pixels, up to 3e-3 for a large sphere
  that nearly touches the focal plane). On an M1 Pro it matches Numba for
  fits of 4,000 pixels and is 2 to 3 times faster above about 25,000
  pixels. The Metal
  kernel applies the `Aberrated` phase itself (the Triton path still
  multiplies by the mask in Python).  It declares `diff_steps`, absolute
  finite-difference steps that single precision resolves, which
  `Optimizer` uses in place of scipy's
- `jaxLorenzMie` — JAX JIT with an analytical Jacobian; single spheres only
  (clusters fall back to NumPy) and it recompiles when the number of partial
  waves changes, so it is slower than Numba on a CPU
- `AberratedLorenzMie` — adds phase masks for the five primary Seidel
  aberrations (defocus, spherical, coma, astigmatism, distortion) and a
  constant `piston`; `from pylorenzmie.theory import AberratedLorenzMie` is
  built on the same calculator as `LorenzMie` (Numba if it works), and the
  NumPy one is `pylorenzmie.theory.Aberrated.AberratedLorenzMie`

`from pylorenzmie.theory import LorenzMie` is `numbaLorenzMie` when Numba works
and the NumPy class otherwise. The GPU backends and JAX are never chosen
automatically; select one with the environment variable `PYLORENZMIE_BACKEND`
(`numpy`, `numba`, `torch`, `jax` or `cupy`; an unavailable choice raises
`ImportError`) or import the class from its module.

### `analysis/` — Fitting pipeline

**`Localizer`** — detects ring-like features using `CircleTransform` + trackpy,
returns bounding boxes as `pandas.DataFrame` with columns `x_p`, `y_p`, `bbox`.

**`Estimator`** — estimates initial particle parameters (position, radius) from
a feature image using azimuthal analysis of the fringe pattern.

**Global estimators** — `DEEstimator`, `RadialEstimator` (the radial
profile, for spheres) and `PairEstimator` (two spheres) search for starting
values with differential evolution; `MLPEstimator` is a trained network.  The
search is one method of the `_DESearch` mixin in `DEEstimator.py`, which
refuses `workers != 1` for a calculator with `fork_safe = False`.  Their
`bounds` are in the units of the parameters: **`z_p` in pixels**, like `x_p`
and `y_p`, and `a_p` in μm.  `bounds=None` (the default) searches `z_p` from
1 to 200 μm at the magnification of the instrument (`default_bounds`), so
the default does not depend on the camera; bounds that are given are taken
as they are.  A seed makes an estimate reproducible (`Mask` takes it too).

**`Hologram`** — a normalized image with its pixel coordinates and,
optionally, `saturated`, which only the raw image can tell
(`Normalizer.saturated`).  `excluded` (saturated, NaN or infinite) is what
`Feature` and `lmtool` leave out of estimates and fits.  Do not infer
saturation from the values of normalized data.

**`Mask`** — selects which pixels participate in the fit (never those in
its `exclude`; supports random subsampling via `fraction`: exactly
`round(fraction * n)` of the usable pixels, drawn from a private generator;
`seed` makes the draw reproducible).

**`Optimizer(LMObject)`** — wraps `scipy.optimize.least_squares`, and
`analysis.broyden` for the setting `method='broyden'` (a little more reliable
than `lm` in double precision at about the same cost; least squares without
bounds or robust loss).  `settings['f_scale'] = 'auto'`, which setting `robust`
selects, matches the scale of a robust loss to the residuals of a least-squares
fit made first (scipy's scale of 1 noise unit discounts many good pixels of
real holograms). The `method` attribute must be compatible with the model's
`method`. Properties `fixed` and `variables` control which particle/instrument
parameters are held constant vs.  optimized; a name that the model does not
have raises a `ValueError`. Returns a `pandas.Series` with fitted values,
uncertainties (infinite for a parameter that the data do not determine), and
reduced χ².  A subclass puts another solver in `Optimizer._solve` (which
returns an `OptimizeResult`) and, if it does not keep the Jacobian, overrides
`_covariance`.  `DeviceOptimizer` does so for `settings['method'] = 'device'`:
`analysis.devicelm.device_least_squares` runs the fit on the GPU (least squares
or the Cauchy loss, no bounds; the same uncertainties), 2 to 6 times faster
than scipy for 40,000 pixels or more and no faster for 10,000 or fewer.  The
covariance comes from a Jacobian by central differences at the solution (good
to 0.4% in single precision, where forward differences are off by 5% at 3 um).
Its subclasses `cupyOptimizer` and `torchOptimizer` (import it from its module,
because torch is slow to import) give the library: `devicelm.ArrayOps` holds
the few operations that the solver needs.  `Optimizer.for_model(model)` (which
`Feature`, so `Frame`, and `lmtool` use) returns the GPU optimizer of a GPU
calculator, and `settings['method'] = 'auto'`, their default, runs the device
solver from `auto_threshold` (20,000) pixels and scipy's below.

**`CapsuleEstimator`** — fits the hologram of a rod-like cell in stages: the
effective sphere, a seed grid of orientations on a subsample of the pixels
(`subsample`), then the pose, the length, and the radius and index on a
fraction of the pixels (`early_fraction`), and a polish on all of them,
repeated from places on either side of the best fit, which can stall.  It
challenges the result with the mirror state (tilt of the opposite sign):
`dchi2` below about 20 (60 for noise that neighboring pixels share, as in
`ecolitool`) means that the sign of the tilt is not determined.
`check` is called before each hologram, so that a thread can cancel it.
`CapsuleTracker` follows a cell through frames with the shape fixed (`track`
for crops, `follow` for whole images, with a region that moves), each
frame started from the last and challenged with the opposite tilt, and fits
the shape to several frames at once.

**`FastCapsuleEstimator`** — the same fit in a fraction of a second, for cells
that scatter weakly: `RayleighSommerfeld.locate` gives the side, the height and
the azimuth, `_scan` the starts for the height and the spherical aberration
(which move the focus together), and `_Model` is the transform of a capsule on
the sphere of wavevectors, with three orders of the delay in the cell.
`_capsuleform.py` computes that transform and its derivatives with Numba, on
one thread (fit many cells in processes); `_Model.shape` is the reference in
NumPy, used without Numba.  Its aberration is that of
`Aberrated`.  `python tools/benchmark_cells.py --fast` scores it.

**`CellAnalyzer`** — every cell in every image: `RayleighSommerfeld.find` gives
the places, `FastCapsuleEstimator` fits them one after the other to what the
others leave, trackpy links them, and a second pass holds one shape for each
cell (`_shape`) and settles the signs of the tilts (`_signs`).  Its work on an
image is a function of the module (`_find`, `_refit`), because processes run
it.  `python tools/benchmark_tracks.py` scores it.

**`MotionBlur`** — a prototype: the displacement of a particle during the
exposure, from the contrast that its rings lose along the motion.  `measure`
(one hologram) is the only fit; `analyze` and `combine` (an image or several),
`velocity` (known exposure time) and `exposure` (known velocities) build on
it.  They work with `blur_c` and `blur_s`, the square of the displacement
times the cosine and sine of twice its direction, because their errors average
to zero.  `background` is the part that is not motion.  The idea is that of
Dixon, Cheong and Grier, *Opt. Express* **19**, 4393 (2011); cite it wherever
the method is described.  `python tools/make_motionblur_figure.py` draws the
figure of its guide.

**`RadialOptimizer`** — the fast fit of one `Sphere`, for the video pipeline of
CATCH and wherever many holograms are fitted.  The field is computed on two
lines and looked up (`_fieldlines.field_at`, one source for Numba and NumPy),
and the pixels are averaged in 24 sectors of rings of 0.5 pixel.  An average
belongs at the mean *radius* of its pixels: their center of mass is inside the
arc, which biased `z_p` by many standard errors.  The search uses the radial
profile, with derivatives over a wide step (`_WIDE`) because the resonances of
large spheres mislead a narrow one.  Costs are `N log(chi2)`: the scale of the
noise is free.  A microscope that is not ideal overrides `record`.

**`Feature`** — bundles a data array, coordinates, `Mask`, `LorenzMie` model,
`Estimator`, and `Optimizer` for a single particle. Call `estimate()` then
`optimize()`.

**`Frame(LMObject)`** — full-image pipeline. Call `frame.analyze(image)` to
run `detect() → estimate() → optimize()` on all features; returns a
`pandas.DataFrame` of results.  A particle whose estimate or fit fails is
logged and has a row with `success` False; the others are kept.

**`Trajectory`** — aggregates `Frame` results over time for particle tracking.

### `reconstruction/` — Light in a volume, without a model of the object

**`RayleighSommerfeld`** refocuses a region of a hologram, deconvolves the
volume (Dixon, Cheong and Grier, 2011) and locates a small object.  It is a
general tool, for aggregates (Wang et al., 2016) and other samples as much as
for the cells whose fits start from it: keep its documentation so
(`docs/reconstruction.rst`).
Lengths are in μm, except positions in the image.  It imports only
`Instrument`, and nothing from `analysis`: keep it so.

### `lmtool/` — GUI application

PyQtGraph-based interactive tool (`LMTool.py`). Loads hologram images, allows
interactive fitting, and displays results.  `LMTool` can serve another kind of
particle: the class attribute `tableClass` is the table of particles (its
`ESTIMATED` names what an estimate gives), and `estimateTask()` returns the
function that the Estimate action runs.  CATCH gets the optics and `spherical`
of the panel; `run_calibrate` measures `spherical` with CATCH's calibrator, and
`_onCalibrated` asks before it uses a doubtful result.

### `ecolitool/` — GUI application for rod-like cells

`ecolitool` (the command, or `python -m pylorenzmie.ecolitool`) is `lmtool`
with a `TMatrixLorenzMie` and a panel for the shape and orientation of the
cell.  `EColiTool(LMTool)` adds the Flip Tilt action (swaps the pose for the
mirror state that Estimate found) and the outline of the shadow of the cell;
its `localizerClass`, `CellLocalizer`, refines each place to a center of
symmetry and sizes a region by the reach of the fringes above the background
(for cells, not for spheres; its lengths are in μm, so it needs
`magnification`); `tasks.run_capsule_estimate` runs `FastCapsuleEstimator` on
the whole image in the worker thread, scores the result with the T-matrix, fits
with it (`_polish`) only if the score is poor, and warns of a poor fit or an
undetermined sign (`problems`).  Track Cell runs `tracking.run_capsule_track`,
which follows the cell (`FastCapsuleEstimator.follow`) through files, forward
and backward from the image that is shown, and Refine Shape runs
`tracking.run_refine_shape`, a joint fit of the shape to some of them.  Track
All Cells runs `tracking.run_track_all`, a `CellAnalyzer` that reads files with
the background of the window (`FileTracker`); its table has a column
`particle`, which tells it from the track of one cell.  A preview: tested on
synthetic holograms and a few recorded ones.  Like `lmtool` it is a package
without `__init__.py`, and its tests need Qt and Numba.  The synthetic example
images in `docs/tutorials/ecoli_*.png` come from
`tools/make_ecoli_examples.py`, and a test checks that they agree.

### `utilities/` — Helpers

Background normalization (`normalizer.py`), a running median (`vmedian.py`),
an estimate of the noise of an image (`noise.py`), the refractive index of
water (`water.py`), and the example holograms that ship with the package
(`example_hologram.py`).

## Test conventions

- Tests use `unittest`; the runner is `pytest`.
- All test images live in `tests/data/`, and its `README.md` says what they
  are.  Reference them via
  `Path(__file__).parent / 'data' / 'filename.png'`.
- `tests/conftest.py` delivers the queued Qt calls of each test when it ends.
- `# pragma: no cover` on all `if __name__ == '__main__':` guards.
- Every source directory is tested: `tests/test_tools.py` loads the scripts of
  `tools/` from their files (importing one must not do its work), and checks
  that the splash image that ships is what `tools/make_splash.py` makes.  A
  script is a `main()` and a guard, so that a test can import it.

## Documentation

Each page has one reader and one purpose; keep a new text where its reader
looks, and link instead of repeating.  `README.md` persuades and starts;
`docs/quickstart.rst` teaches fits in Python; `lmtool.rst` and `ecolitool.rst`
are for people who do not program; `reconstruction.rst`, `celltracker.rst`,
`motionblur.rst` and `training.rst` explain a method each; `architecture.rst` and `extending.rst`
are for people who change the package; `references.rst` has the literature;
`docs/api/` is reference only.  A guide says what a thing is for before how it
works, shows a figure, and ends with its limitations.  The pictures of the
programs come from `tools/make_screenshots.py`: run it after a change to a
window.

`DECISIONS.md` has the choices that have been made and the measurements behind
them, `TODO.md` only open work, and `CHANGELOG.md` what changed for users.
Finish an item of `TODO.md` by deleting it.  Read `DECISIONS.md` before
reopening a question.  Measurements, dates and history do not belong in a
guide of `docs/`.  An example in `README.md` or in a guide must run as it is
printed: `tests/test_docs.py` runs them.

Sphinx documentation uses the **PyData Sphinx Theme** (`pydata-sphinx-theme`)
with NYU brand colors applied via `docs/_static/nyu.css`:

- Links and accents: NYU violet `#8900e1`
- Hover and inline code: NYU purple `#57068c`
- Dark mode: tints of violet, because the brand colors are too dark to read
  there.  The file is that of QVideo: keep them the same.

`docs/conf.py` key settings:
- `html_theme = 'pydata_sphinx_theme'`
- Version read via `importlib.metadata.version('pylorenzmie')`
- `autodoc_mock_imports` covers `cupy`, `numba`, `torch`, `pyqtgraph`,
  `trackpy` (unavailable on doc-build hosts)
- NumPy-style docstrings via `sphinx.ext.napoleon`
