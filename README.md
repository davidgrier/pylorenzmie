# pylorenzmie: holographic microscopy with Lorenz-Mie theory

[![PyPI version](https://img.shields.io/pypi/v/pylorenzmie)](https://pypi.org/project/pylorenzmie/)
[![Python versions](https://img.shields.io/pypi/pyversions/pylorenzmie)](https://pypi.org/project/pylorenzmie/)
[![License](https://img.shields.io/pypi/l/pylorenzmie)](https://github.com/davidgrier/pylorenzmie/blob/master/LICENSE)
[![Documentation](https://readthedocs.org/projects/pylorenzmie/badge/?version=latest)](https://pylorenzmie.readthedocs.io)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20784723.svg)](https://doi.org/10.5281/zenodo.20784723)
[![Tests](https://github.com/davidgrier/pylorenzmie/actions/workflows/test.yml/badge.svg)](https://github.com/davidgrier/pylorenzmie/actions/workflows/test.yml)

**pylorenzmie** measures microscopic objects from their holograms.  In an in-line
holographic microscope, the light that an object scatters interferes with the
rest of the laser beam, and a camera records the pattern of rings.  Fitting
that pattern with the theory of light scattering gives the position of a
colloidal sphere in three dimensions, its size and its refractive index, all
from a single image.

<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/lmtool/LMTool_FitWidget.png" width="75%" alt="The program lmtool, showing the recorded hologram of a sphere, the fitted model, and the difference between them">

*The hologram of a micrometer-scale sphere (left), the fitted model (center)
and what the model leaves (right), in the interactive program `lmtool`.*

## Features

- **Fits with a physical model.**  Spheres, coated spheres, clusters and
  rod-like cells, with uncertainties for every parameter.
- **Whole images.**  Find every particle in an image and fit them all.
- **Reconstruction without a model.**  Refocus a hologram at any height, or
  see the shape of a protein aggregate in three dimensions.
- **Bacteria.**  Measure every swimming cell in a movie: position,
  orientation, length and width.
- **Interactive programs.**  `lmtool` for spheres and `ecolitool` for cells
  need no programming.
- **Speed.**  Compiled code for the processor, and optional support for
  NVIDIA and Apple GPUs.
- **Real microscopes.**  Models of the aberrations of the lens, and care for
  dark counts, saturated pixels and uneven illumination.

## Installation

```sh
pip install "pylorenzmie[numba,pyqt6]"
lmtool                        # try it, with a hologram that is included
```

pylorenzmie needs Python 3.11 or later.  `pip install pylorenzmie` installs
only what scripts need.  Extras add the rest:

| Extra | What it adds |
|-------|--------------|
| `numba` | Fast calculations on the processor (recommended) |
| `pyqt6` or `pyqt5` | The interactive programs |
| `torch` | Calculations on GPUs, including those of Apple |
| `gpu` or `gpu12` | Calculations on NVIDIA GPUs with CuPy, for CUDA 13 or 12 |
| `jax` | Calculations with JAX |

`ecolitool` needs both `numba` and a Qt extra.  PySide6 (`pyside6`) is
experimental.

## Quick start

Fit the hologram of a sphere that is included with the package:

```python
from pylorenzmie.analysis import Feature
from pylorenzmie.theory import Instrument, LorenzMie
from pylorenzmie.utilities import example_hologram

instrument = Instrument(wavelength=0.447,       # of the laser, in vacuum [μm]
                        magnification=0.048,    # size of a pixel [μm]
                        n_m=1.340)              # refractive index of water
feature = Feature(example_hologram(), model=LorenzMie(instrument=instrument))

# what is known about the sample: height [pixels], radius [μm] and index
feature.estimator.bounds = {'z_p': (50, 1000),
                            'a_p': (0.25, 3),
                            'n_p': (1.35, 1.8)}
feature.estimate()
result = feature.optimize()
print(result)
```

The result has the position (`x_p`, `y_p`, `z_p`, in pixels), the radius
(`a_p`, about 1.1 μm) and the refractive index (`n_p`, about 1.41), each with
its uncertainty.

The model also works the other way, and computes the hologram of a particle:

```python
from pylorenzmie.theory import Sphere

model = LorenzMie(instrument=instrument)
model.coordinates = model.meshgrid((201, 201))
model.particle = Sphere(a_p=1., n_p=1.59, x_p=100., y_p=100., z_p=200.)
hologram = model.hologram().reshape(201, 201)
```

The [quickstart](https://pylorenzmie.readthedocs.io/en/latest/quickstart.html)
continues with your own images, whole frames and faster fits.

## Programs

**lmtool** fits spheres interactively.  Open an image, choose a particle, and
compare the model with the data as you change the parameters or let the
program fit them.  See the [guide to lmtool](https://pylorenzmie.readthedocs.io/en/latest/lmtool.html).

**ecolitool** does the same for rod-like cells such as *E. coli*, and can
follow every cell through a sequence of images.  It is a preview: it has been
tested on simulated holograms and on a few recorded ones, and its sizes have
not yet been compared with another measurement.  See the
[guide to ecolitool](https://pylorenzmie.readthedocs.io/en/latest/ecolitool.html).

<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/tutorials/ecolitool_image.png" width="60%" alt="ecolitool, with the outline of a cell drawn on its hologram">

## Learn more

| To | Read |
|----|------|
| Compute and fit holograms in Python | [Quickstart](https://pylorenzmie.readthedocs.io/en/latest/quickstart.html) |
| See objects without a model of them | [Holographic reconstruction](https://pylorenzmie.readthedocs.io/en/latest/reconstruction.html) |
| Track bacteria in a movie | [Tracking every cell in a movie](https://pylorenzmie.readthedocs.io/en/latest/celltracker.html) |
| Measure motion from a blurred hologram | [Measuring motion](https://pylorenzmie.readthedocs.io/en/latest/motionblur.html) |
| Know the units, signs and definitions | [Conventions](https://pylorenzmie.readthedocs.io/en/latest/conventions.html) |
| Look up a class | [API reference](https://pylorenzmie.readthedocs.io/en/latest/api/index.html) |
| Find the papers behind the methods | [References](https://pylorenzmie.readthedocs.io/en/latest/references.html) |
| Update to a new version | [Changelog](https://github.com/davidgrier/pylorenzmie/blob/master/CHANGELOG.md) |

There are also notebooks:
[fitting a hologram](https://github.com/davidgrier/pylorenzmie/blob/master/docs/Fitting.ipynb),
[analyzing a frame](https://github.com/davidgrier/pylorenzmie/blob/master/docs/FrameAnalysis.ipynb),
[fitting a single frame](https://github.com/davidgrier/pylorenzmie/blob/master/docs/tutorials/SingleFrame.ipynb),
[holograms of several spheres](https://github.com/davidgrier/pylorenzmie/blob/master/docs/MultiSphere.ipynb),
[video analysis](https://github.com/davidgrier/pylorenzmie/blob/master/docs/Video_analysis.ipynb)
and [the building blocks of the model](https://github.com/davidgrier/pylorenzmie/blob/master/docs/tutorials/Theory.ipynb).

To report a problem, ask a question or contribute, see
[CONTRIBUTING.md](https://github.com/davidgrier/pylorenzmie/blob/master/CONTRIBUTING.md).

## Citing pylorenzmie

If pylorenzmie contributes to a publication, please cite the software
([doi:10.5281/zenodo.20784723](https://doi.org/10.5281/zenodo.20784723)) and
the method:

- S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang, A. van Blaaderen,
  P. van Oostrum and D. G. Grier, "Characterizing and tracking single
  colloidal particles with video holographic microscopy," *Optics Express*
  **15**, 18275-18282 (2007).
- C. Martin, L. E. Altman, S. Rawat, A. Wang, D. G. Grier and V. N. Manoharan,
  "In-line holographic microscopy with model-based analysis," *Nature Reviews
  Methods Primers* **2**, 83 (2022).

## Authors

David G. Grier (New York University), Lauren Altman, Fook Chiong Cheong,
Mark D. Hannel, Sanghyuk Lee, Michael O'Brien, Sarah Odeh, Kaitlynn Snyder,
Jackie Sustiel

## License

[GPLv3](https://github.com/davidgrier/pylorenzmie/blob/master/LICENSE)

## Acknowledgements

Work on this project at New York University is supported by the National
Science Foundation of the United States under award number DMR-2428983.
