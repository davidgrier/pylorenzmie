# Holographic reconstruction

A hologram looks like a flat pattern of rings, but it encodes the light
scattered by everything in the sample, in three dimensions.  This package
recovers that light.  From a single normalized hologram, `RayleighSommerfeld`
can

- **refocus** the image at any height, after the experiment is over;
- **reconstruct a volume** that shows where objects are and what shape they
  have;
- **find** every object in the field of view; and
- **locate** a small object and measure its orientation in the plane.

Unlike the fits in the rest of `pylorenzmie`, reconstruction does not assume
that the object is a sphere, a rod, or anything else.  It is the tool to reach
for when no model applies, as with protein aggregates, or when you want to see
what is in the sample before deciding how to model it.

![Four panels: hologram, refocused image, and two projections of the
volume](../docs/images/reconstruction_cell.png)

*A swimming* E. coli *cell.  The recorded hologram (left) gives little hint of
the cell's shape.  Refocusing to the plane of the cell, 29 μm from the focal
plane, reveals a rod.  The deconvolved volume isolates the cell from its
surroundings, seen here from above and from the side.*

## Quick start

This example reconstructs the cell in the figure, using a hologram that is
included with `pylorenzmie`:

```python
import numpy as np
from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory import Instrument
from pylorenzmie.utilities.example_hologram import example_hologram

hologram = example_hologram('ecoli.png').data        # background is 1
instrument = Instrument(wavelength=0.640,            # vacuum wavelength [μm]
                        magnification=0.173,         # pixel size [μm]
                        n_m=1.3315)                  # refractive index of water

rs = RayleighSommerfeld(instrument, spacing=0.12)

# What is in the image?
places = rs.find(hologram)                           # x_p, y_p [pixels]

region = rs.region(hologram, center=(874, 199))      # around the cell [pixels]

# Where is the cell, and which way does it point?
place = rs.locate(region)

# What would the microscope have seen, focused on the cell?
field = rs.field(region, np.array([-28.75]))[0]      # height [μm]
image = np.abs(1 + field)**2

# What does the cell look like in three dimensions?
heights = np.arange(-40, -16, 0.25)                  # [μm]
volume = rs.deconvolve(region, heights)              # (height, y, x)
from_above = volume.max(axis=0)
from_the_side = volume.max(axis=1)
```

Heights are measured from the microscope's focal plane.  They are negative
here because the cell is below it.

## How it works

**Back-propagation.**  A hologram records the interference between the
illumination and the light that the sample scatters.  When the scattering is
weak, subtracting the background leaves the scattered field in the focal
plane.  The Rayleigh-Sommerfeld propagator then carries that field to any
other plane.  In Fourier space this is just a multiplication by a phase, so
each plane costs one fast Fourier transform.

**Deconvolution.**  Stacking planes yields a volume in which each object is a
bright spot, blurred by the converging and diverging light around it.  That
blur is known exactly, because the same propagator predicts the image of a
single point.  Dividing it out leaves a much cleaner picture of the object,
with nothing to calibrate.

![Four panels: hologram, refocused image, and two projections of the
volume](../docs/images/reconstruction_aggregate.png)

*A test with a known answer: the simulated hologram of five 0.6 μm spheres at
different heights.  No single plane brings them all into focus, but the
deconvolved volume resolves all five at their true positions (circles).*

## Limitations

- **Resolution is poorer along the optical axis**, about 1 μm, compared with a
  few tenths of a micrometer in the plane.
- **The volume maps light, not material.**  Brightness is not a measure of
  refractive index, and objects much larger than the wavelength act as lenses
  that focus light beyond themselves.
- **Scattering must be weak.**  Dense samples, in which light scatters more
  than once, are not reconstructed faithfully.
- **Each object has a twin** on the opposite side of the focal plane.  Keep the
  sample at least a few micrometers from the focal plane, and reconstruct one
  side.

For precise sizes and refractive indexes, fit a model instead.  The
reconstruction is a good source of starting values: it is how `ecolitool`
begins each fit.

## Learn more

The [guide](../docs/reconstruction.rst) covers the mathematics, further
examples, and a full list of references.  The methods implemented here were
introduced in:

- S.-H. Lee and D. G. Grier, "Holographic microscopy of holographically trapped
  three-dimensional structures,"
  [*Optics Express* **15**, 1505 (2007)](https://doi.org/10.1364/OE.15.001505).
  *Rayleigh-Sommerfeld back-propagation.*
- L. Dixon, F. C. Cheong and D. G. Grier, "Holographic deconvolution microscopy
  for high-resolution particle tracking,"
  [*Optics Express* **19**, 16410 (2011)](https://doi.org/10.1364/OE.19.016410).
  *Volumetric deconvolution.*
- C. Wang, X. Zhong, D. B. Ruffner, A. Stutt, L. A. Philips, M. D. Ward and
  D. G. Grier, "Holographic characterization of protein aggregates,"
  [*Journal of Pharmaceutical Sciences* **105**, 1074
  (2016)](https://doi.org/10.1016/j.xphs.2015.12.018).
  *Application to irregular objects.*
