# pylorenzmie

[![PyPI version](https://img.shields.io/pypi/v/pylorenzmie)](https://pypi.org/project/pylorenzmie/)
[![Python versions](https://img.shields.io/pypi/pyversions/pylorenzmie)](https://pypi.org/project/pylorenzmie/)
[![License](https://img.shields.io/pypi/l/pylorenzmie)](https://github.com/davidgrier/pylorenzmie/blob/master/LICENSE)
[![Documentation](https://readthedocs.org/projects/pylorenzmie/badge/?version=latest)](https://pylorenzmie.readthedocs.io)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20784723.svg)](https://doi.org/10.5281/zenodo.20784723)
[![Tests](https://github.com/davidgrier/pylorenzmie/actions/workflows/test.yml/badge.svg)](https://github.com/davidgrier/pylorenzmie/actions/workflows/test.yml)

Python routines for tracking and characterizing colloidal particles
with in-line holographic video microscopy (HVM)

## What pylorenzmie does
`pylorenzmie` provides a set of python classes for interacting with and
analyzing holographic microscopy data. The hologram of a colloidal
particle encodes comprehensive information about the particle's size,
composition, and location in three dimensions. This package extracts
that information by fitting a recorded hologram to a generative model
based on the Lorenz-Mie theory of light scattering.

It also [reconstructs the light in a volume](https://pylorenzmie.readthedocs.io/en/latest/reconstruction.html)
by Rayleigh-Sommerfeld back-propagation and deconvolution, which needs no model
of the object: it shows the shapes of irregular objects such as protein
aggregates, and refocuses a hologram at any height.

<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/tutorials/crop.png" alt="Typical Hologram"
width="200"/>

## Documentation
The documentation is on [Read the Docs](https://pylorenzmie.readthedocs.io/en/stable/):

* the [quickstart](https://pylorenzmie.readthedocs.io/en/stable/quickstart.html)
  shows how to compute and fit holograms,
* the [API reference](https://pylorenzmie.readthedocs.io/en/stable/api/theory.html)
  describes the classes, and
* the [changelog](https://github.com/davidgrier/pylorenzmie/blob/master/CHANGELOG.md)
  lists what changed in each release and how to update.

The tutorial notebooks are rendered on GitHub:
[fitting a hologram](https://github.com/davidgrier/pylorenzmie/blob/master/docs/Fitting.ipynb),
[analyzing a frame](https://github.com/davidgrier/pylorenzmie/blob/master/docs/FrameAnalysis.ipynb),
[fitting a single frame](https://github.com/davidgrier/pylorenzmie/blob/master/docs/tutorials/SingleFrame.ipynb),
[holograms of several spheres](https://github.com/davidgrier/pylorenzmie/blob/master/docs/MultiSphere.ipynb),
[video analysis](https://github.com/davidgrier/pylorenzmie/blob/master/docs/Video_analysis.ipynb)
and [the building blocks of the model](https://github.com/davidgrier/pylorenzmie/blob/master/docs/tutorials/Theory.ipynb).
The documentation of the development version is
[here](https://pylorenzmie.readthedocs.io/en/latest/).

To report a problem or to contribute, see
[CONTRIBUTING.md](https://github.com/davidgrier/pylorenzmie/blob/master/CONTRIBUTING.md).

## Installation
`pylorenzmie` requires Python 3.11 or later:

```sh
pip install pylorenzmie
```

Optional extras add faster calculators:
`pip install pylorenzmie[numba]` (recommended: a fast CPU calculator),
`pylorenzmie[torch]` (GPUs, including Apple silicon), `pylorenzmie[gpu]`
(NVIDIA GPUs with CuPy for CUDA 13; `pylorenzmie[gpu12]` for CUDA 12),
`pylorenzmie[jax]`, and `pylorenzmie[pyqt6]` or `[pyqt5]` (a Qt binding and
PyTables, which the `lmtool` application needs; `[gui]` is the same as
`[pyqt6]`).  PySide6 (`[pyside6]`) is experimental.
Extras can be combined, as in `pip install pylorenzmie[numba,torch]`.

## Example
Compute the hologram of a polystyrene sphere that is 1 micrometer in radius
and 200 pixels from the focal plane:

```python
from pylorenzmie.theory import LorenzMie, Sphere

model = LorenzMie()
model.coordinates = model.meshgrid((201, 201))
model.particle = Sphere(a_p=1., n_p=1.59, x_p=100., y_p=100., z_p=200.)
hologram = model.hologram().reshape(201, 201)
```

The [quickstart](https://pylorenzmie.readthedocs.io/en/stable/quickstart.html)
goes on to fit recorded holograms.

## Interactive particle tracking and characterization
`pylorenzmie` includes a GUI application called `lmtool`
for interacting with experimentally recorded holograms.

<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/lmtool/LMTool_ImageWidget.png" alt="LMTool image screen" width="30%"/>
<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/lmtool/LMTool_ProfileWidget.png" alt="LMTool profile screen" width="30%"/>
<img src="https://raw.githubusercontent.com/davidgrier/pylorenzmie/master/docs/lmtool/LMTool_FitWidget.png" alt="LMTool fit screen" width="30%"/>

### Rod-like cells
`ecolitool` is the same program for holograms of rod-like cells such as
*E. coli*.  It fits a spherocylinder, with its position, radius, length,
refractive index and orientation as parameters, and tells whether the data
determine the sign of its tilt.  It needs Numba:
`pip install pylorenzmie[pyqt6,numba]`, then `ecolitool image.png`.  It is a
preview, tested on synthetic holograms; see the
[documentation](https://pylorenzmie.readthedocs.io/en/stable/ecolitool.html).

## Authors
David G. Grier (New York University), Lauren Altman, Fook Chiong Cheong,
Mark D. Hannel, Sanghyuk Lee, Michael O'Brien, Sarah Odeh, Kaitlynn Snyder,
Jackie Sustiel

## Licensing.
[GPLv3](https://github.com/davidgrier/pylorenzmie/blob/master/LICENSE)

## References:
### Lorenz-Mie analysis of colloidal particles
1. S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang,
   A. van Blaaderen, P. van Oostrum and D. G. Grier,
   "Characterizing and tracking single colloidal particles with video
   holographic microscopy,"
   _Optics Express_ **15**, 18275-18282 (2007).
1. C. Martin, L. E. Altman, S. Rawat, A. Wang, D. G. Grier and V. N. Manoharan,
   "In-line holographic microscopy with model-based analysis,"
   _Nature Reviews Methods Primers_ **2**, 83 (2022).

### Holography of swimming bacteria
1. A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking E. coli runs and
   tumbles with scattering solutions and digital holographic microscopy,"
   _Optics Express_ **24**, 23719-23725 (2016).
   Fits a scattering model of a spherocylinder to holograms of E. coli;
   the model of `ecolitool`.
1. F. C. Cheong, C. C. Wong, Y. Gao, M. H. Nai, Y. Cui, S. Park,
   L. J. Kenney and C. T. Lim, "Rapid, high-throughput tracking of
   bacterial motility in 3D via phase-contrast holographic video
   microscopy," _Biophysical Journal_ **108**, 1248-1256 (2015).
1. S. A. Matthews _et al._, "Real-time 3D tracking of swimming microbes
   using digital holographic microscopy and deep learning," _PLoS ONE_
   **19**, e0301182 (2024).
1. A. E. Balaev, K. N. Dvoretski and V. A. Doubrovski, "Determination of
   refractive index of rod-shaped bacteria from spectral extinction
   measurements," _Proceedings of SPIE_ **5068**, 375-380 (2003).
1. C.-W. Tai, A. Ahmadzadegan, A. Ardekani and V. Narsimhan, "A forward
   reconstruction, holographic method to overcome the lens effect during 3D
   detection of semi-transparent, non-spherical particles," _Soft Matter_
   **19**, 115-127 (2023).
1. A. Wang, T. G. Dimiduk, J. Fung, S. Razavi, I. Kretzschmar,
   K. Chaudhary and V. N. Manoharan, "Using the discrete dipole
   approximation and holographic microscopy to measure rotational dynamics
   of non-spherical colloidal particles," _Journal of Quantitative
   Spectroscopy and Radiative Transfer_ **146**, 499-509 (2014).

### Lorenz-Mie theory of light scattering
1. C. F. Bohren and D. R. Huffman, Absorption and Scattering of Light
   by Small Particles (Wiley 1983).
1. M. I. Mishchenko, L. D. Travis and A. A. Lacis, Scattering
   Absorption and Emission of Light by Small Particles (Cambridge
   University Press, 2002).
1. G. Gouesbet and G. Gréhan, Generalized Lorenz-Mie Theories
   (Springer, 2011).

### T-matrix method (the spherocylinder of `ecolitool`)
1. P. C. Waterman, "Symmetry, unitarity, and geometry in electromagnetic
   scattering," _Physical Review D_ **3**, 825-839 (1971).
1. M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix
   computations of light scattering by nonspherical particles: a review,"
   _Journal of Quantitative Spectroscopy and Radiative Transfer_ **55**,
   535-575 (1996).
1. M. I. Mishchenko and L. D. Travis, "Capabilities and limitations of a
   current FORTRAN implementation of the T-matrix method for randomly
   oriented, rotationally symmetric scatterers," _Journal of Quantitative
   Spectroscopy and Radiative Transfer_ **60**, 309-324 (1998).

### Computational methods
1. W. Yang, "Improved recursive algorithm for light scattering
   by a multilayered sphere," _Applied Optics_ **42**, 1710--1720 (2003).
1. O. Pena and U. Pal, "Scattering of electromagnetic radiation
   by a multilayered sphere," _Computer Physics Communications_
   **180**, 2348-2354 (2009).
1. W. J. Wiscombe, "Improved Mie scattering algorithms,"
   _Applied Optics_ **19**, 1505-1509 (1980).
1. A. A. R. Neves and D. Pisignano, "Effect of finite terms on the
   truncation error of Mie series," _Optics Letters_ **37**,
   2481-2420 (2012).

## Acknowledgements
Work on this project at New York University is supported by the
National Science Foundation of the United States
under award number DMR-2428983.
