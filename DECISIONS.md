# pylorenzmie: decisions

Choices that have been made, with the reason for each and, where there is one,
what would reopen it, and the measurements behind them.  Open work is in
[TODO.md](TODO.md), and what changed for users in
[CHANGELOG.md](CHANGELOG.md).  The details of the older entries are in the
history: `git show 2d2d0a2:TODO.md`.

## Results and errors

- **Nothing that was asked for is replaced silently** (2026-12-27).  A name
  that an object does not have, or a mask of the wrong shape, is an error, and
  nothing is set.  A misspelled `fixed` used to leave the parameter free.
- **An unknown value does not look like a result** (2026-12-27).  The
  uncertainty of a parameter that the data do not determine is infinite, an
  estimate that failed is NaN, and a fit that failed has no result.
- **One particle that fails does not lose the others** (2026-12-27).  Its row
  has `success` False and the log says why.  Only errors of arithmetic, of
  values and of a solver are caught; a mistake in the program is raised.
- **Saturation comes from the raw image.**  Normalized values cannot show it:
  the brightest pixel is not saturated just because it is the brightest.
- **`hologram()` has no `cartesian` argument** (2026-12-27).  An intensity does
  not depend on the components of the field.  Leaving out the projection of
  two components would save 0.1 to 0.9% of the time with Numba, and works for
  one particle only.

## Calculators

- **Numba is the default if it works, and NumPy is the reference.**  A GPU
  calculator or JAX is never chosen automatically: a GPU pays off for large
  images, not for the masked fits of a few thousand pixels that are typical.
- **JAX is optional, and its tests are left out of the default run.**  It has
  the analytical Jacobian, but on a processor it is slower than Numba, because
  it compiles again whenever the number of partial waves changes, and it
  computes single spheres only.  Reopen for a use that needs automatic
  differentiation, or a TPU.
- **The GPU calculators work in single precision.**  The error of a hologram
  is far below the noise of a camera, and fits agree with Numba to the noise.
  CuPy can work in double precision, and Apple GPUs cannot.
- **The optimizer goes with the calculator** (`Optimizer.for_model`), and the
  solver with the size of the fit (`'auto'`): on the GPU from 20,000 pixels,
  scipy below.
- **`Aberrated` and `Distorted` both stay.**  The first applies aberrations as
  phase factors and works with every calculator; the second is exact within
  the operator formalism and works with NumPy and Numba.
- **The polarization is a property of the instrument, set and not fitted**
  (2026-12-27).  With the wrong axis (y for x, 201 x 201 pixels at 0.048 um),
  a sphere of 0.75 um and index 1.45 at 10 um changes by less than 0.1 nm in
  height and radius, and the reduced chi-squared rises to 1.09 at a noise of
  0.02.  One of 1.5 um and index 1.59 at 19 um is off by 46 nm in height and
  9 nm in radius, with 1.38.  An error of 5 degrees moves the height of that
  sphere by 0.4 nm: only a camera that is rotated by 90 degrees matters.  The holograms that ship with the package do not
  tell the direction.  The orientation of a cell is measured from the x axis
  of the camera, so that it does not depend on the setting.
- **The model of a cell has spherical aberration, set for the microscope**
  (2026-12-27).  In `Aberrated`, because its phase agrees with a lens model
  on both sides of the focal plane.  Fits of eight recorded cells of E. coli
  that vary it lower chi-squared by up to 11% (regions of 60 to 80 pixels),
  and the radius goes from 0.57-0.83 to 0.42-0.68 um and the index from
  1.338-1.351 to 1.343-1.374.  Ten simulated cells on recorded backgrounds
  give the coefficient to 0.15, also where it is zero.  A simulated cell that
  has 2.0 and is fitted with none comes out 0.12 to 0.23 um too large in
  radius, 0.013 to 0.037 too low in index and 12 to 15 pixels too far from
  the plane.  A region of 40 pixels does not determine it.
- **`ecolitool` estimates the noise from pixels 3 apart, in the region of the
  cell** (2026-12-27); `lmtool` keeps neighbors and the whole image.  In
  recorded frames of E. coli neighbors correlate by 0.33 and pixels 3 apart by
  0.05, and the noise goes from 0.017 at the top to 0.012 at the bottom.  Eight
  fits have residuals of 0.019 to 0.024.  The estimate was 0.0099 for the
  whole image, a multiple of the gray level, and is 0.0145 to 0.0173 for the
  regions, so that the reduced chi-squared is 1.4 to 2.4 and not 3.7 to 5.7.
  Pixels 3 apart are wrong for spheres: 0.06 for a true 0.02 with a sphere of
  1.5 um at 0.12 um/pixel, because the fringes are finer.  A simulated cell
  40 to 80 pixels from the focal plane raises the estimate by up to 30%.
- **The field of a rod is interpolated from a Chebyshev grid** (2026-12-27),
  without its factor `exp(ikr) / r`.  It differs from the field computed at
  every pixel by less than 2e-10 in 60 random cases, and a hologram of
  131 x 131 pixels takes 6 ms rather than 41 (two threads).  Near the focal
  plane it does not pay, and the field is computed at every pixel.
- **`CapsuleTracker` tries the opposite tilt in every frame, and does not
  prefer a pose near the last one** (2026-12-27).  In 64 simulated frames of
  short cells that turn at random, on recorded backgrounds, 13 were off by 49
  to 87 degrees without it and none by more than 10 with it.  In 24 recorded
  frames it corrects 2.  A preference for a smooth motion would overrule the
  data: recorded cells turn by up to 90 degrees between frames, with evidence
  of more than 200 after allowing for shared noise.
- **`CapsuleEstimator` holds the opposite tilt to find the evidence for the
  sign** (2026-12-27).  With the tilt free, the fit returned to the best one,
  and the evidence was near zero for nearly all of 48 simulated cells tilted
  by 0.03 to 0.3 rad.  Held, it is above 60 for all but one of those tilted by
  0.1 or more, and the three whose sign is wrong have less than 10.  Setting
  the shape free too changes it by 2%.
- **`ecolitool` starts from nothing that a fit found** (2026-12-28).  On 32
  simulated cells and microscopes (`tools/benchmark_cells.py`), a fit from
  fixed starting values was right for 9, and an estimate that took the
  spherical aberration for 0 was right for 8, and wrong with a good
  chi-squared for 10.  Estimating the aberration too was right for 31.
- **`CellLocalizer` refines each place to a center of symmetry.**  The circle
  transform alone found 19 of those 32 cells, 3 of 13 with pixels of 0.065
  um.  With an image of coarse pixels and the center of symmetry it ranks
  the cell first in all of them and in 80 others, within 0.6 um.  In
  six recorded frames it is within 1.2 pixels of the fitted position of four
  cells, where the circle transform was up to 16 off.
- **Its seed grid uses about 400 pixels** for a region of any size
  (2026-12-28).  With every fourth pixel in each direction, the regions of
  `CellLocalizer` (163 to 187 pixels wide) took 5 times as many, and the grid
  took 11 to 14 s of 22 to 31.  Four recorded cells end at the same fits.
- **`FastCapsuleEstimator` starts from a reconstruction and fits a model of
  weak scattering**, with closed forms and one Fourier transform for a
  hologram.  On 200 simulated cells that it was not developed on, 196 were
  right (the criteria of `tools/benchmark_cells.py`), with the sign of the
  tilt right in all 184 with evidence, in 0.2 s (median, four at a time).
  `CapsuleEstimator` had 13 of 16 right in 48 s.  On four recorded cells in
  six frames its heights are within 1 um of those of the T-matrix, and it
  finds the aberration (1.8 to 2.5).  A cell seen nearly end-on (tilt above
  1.2) has a poor length and tilt.
- **`ecolitool` estimates and tracks with it, and scores with the T-matrix.**
  Ten recorded cells took 1 to 3 s, and 27 to 220 s before.  The poses of 24
  frames, with the shape held, have reduced chi-squared values within 0.1 of
  those that the T-matrix fits.  A steep cell 6 um from the focal plane came
  out 21% too short with a reduced chi-squared above 2; the fit with the
  T-matrix that a poor score starts takes 3 to 5 s and corrects it.
- **The region that it fits grows with the height** (0.55 times, 9 to 15 um),
  and light that lands beyond the region is left out of the model.  With 9 um
  for every cell, and light that came back in on the other side, 74 of 100
  were right and radii were 6% too large; with both changes, 98 and 1%.
- **`CellAnalyzer` finds cells by refocusing.**  `CellLocalizer` missed 4 to 14%
  of the cells of three simulated movies (8 cells, 640 x 800 pixels), all with
  a neighbor within 30 um, whose fits were right when they started from the
  true place.  The maximum over heights of the refocused intensity found all
  279, brighter than anything else, in a tenth of the time.
- **It takes away each cell before it fits the next, and gives a cell one
  shape.**  On those movies it finds every cell, with no false one and no
  break in a track, the right sign for all tilts, and median errors of 0.01 um
  in the plane, 0.04 to 0.07 um in height, 0.02 rad, 0.007 um in `a_p` and
  0.004 to 0.012 um in `l_p`.  With 26 cells in that field it finds 93%, none
  false, and three tracks break.  These are cells that the model describes;
  the recorded frames have no truth.  `python tools/benchmark_tracks.py`.
- **A typical cell screens the places before the fits.**  It explains 0.18 or
  more of the pattern of a cell, simulated or recorded, and 0.05 or less of
  that of dust, which took most of the time on recorded frames.
- **The polish of a poor fast fit chooses the order again.**  The order of the
  T-matrix is fixed during a fit, and the start of a steep cell is 0.5 um too
  short, so the order can be too low for the cell.  The fit then settles at the
  wrong length with a reduced chi-squared of 1.5 to 1.9, below the limit for a
  warning; it did so on GitHub's runners and for some starts here.  With the
  order chosen again for up to four starts, and `broyden`, 24 of 24 starts
  give the length within 0.06 um.
- **The form factor of the cell is compiled, and the propagator is not.**
  The transform of the capsule took 75% of a fit.  `_capsuleform.py` gives it
  with all of its derivatives in one pass, where NumPy needs five; with the
  light that lands outside of the region left out, a fit went from 0.86 to
  0.22 s (M1 Pro), at the same score (196 of 200).  Eight processes fit a cell
  every 0.05 s, and eight threads every 0.10 s.  For `RayleighSommerfeld`, the
  time went to a phase factor for each height, which is now a product with the
  last one: 73 planes of 147 x 147 pixels take 12 ms rather than 33, or 3 ms
  with `workers=8`.  What is left is the Fourier transforms of scipy, which
  Numba does not make faster.
- **The deconvolved volume is for looking, not for the tilt.**  The method of
  Dixon, Cheong and Grier removes the haze around the focus.  The focus of a
  cell of 2 to 4 um is about as long as the cell, and moments of the volume
  had a correlation of 0.3 with the tilt, before and after deconvolution.
- **It polishes the best fit from places on either side of it**, 10% in the
  radius and 0.3 in a free aberration, until chi-squared falls by less than
  10.  A fit that had stalled with a radius 11% too small had a reduced
  chi-squared of 0.97; the nudge took it to the truth, and 100 lower.  The
  acceptance level is 0.08 above 1 for 51 x 51 pixels, which is 200 in
  chi-squared: a height that was wrong by 2 pixels passed.
- **It starts the effective sphere at eight heights**, four on each side of
  the focal plane.  Four starts gave a wrong height for 2 of 60 simulated
  cells, and eight for none; it takes 1 to 2 s more.
- **The tilt of a cell needs evidence of 60 in `ecolitool`** (2026-12-27).  On
  320 empty patches of those frames the noise of the evidence has 6 times the
  variance that it has for independent pixels.  With 20, up to 5% of the cells
  tilted by 0.03 to 0.06 rad have the wrong sign, and with 60 fewer than 1%.
- **A fitted piston is a diagnostic.**  `Aberrated` has it, and fits hold it
  fixed until it is freed, because it has no physical explanation yet and is
  nearly degenerate with the index of the particle.
- **A thin coating is fitted as an effective sphere**, not as a
  `LayeredSphere`.  A shell of up to about 20 nm with an index close to that of
  the core is below what one hologram can detect, and its thickness and index
  are degenerate.  `LayeredSphere` is for microshells, vesicles and shells of
  high contrast.

## Fitting

- **`lm` is the default method.**  `broyden` is a little more reliable in
  double precision at about the same cost, but takes neither bounds nor a
  robust loss, and does worse in single precision.
- **No analytical Jacobian for Numba** (tried and reverted, 2026-11-24).  It
  matched finite differences to 1e-9 and made fits no faster: on 720 paired
  fits it took 0.96 of the time and gave the same outcome in 717.  It cost 3.8
  to 4.7 holograms, and `lm` with differences spends 5 per iteration.  Reopen
  with a kernel that costs about 2 holograms or less.  It then needs a guard,
  because `Aberrated` and `Distorted` inherit `jac_params`, and a check over
  many fits that the results are the same: in 3 of 12 fits of large spheres
  the two Jacobians ended in different places.
- **No batched solver on `torchLorenzMieBatch`.**  Its kernel makes about 6,500
  holograms of 4,000 pixels a second, and eight cores with Numba 10,000.
  Reopen if the Triton kernel gets faster.
- **Overlapping boxes are not paired, and poor fits are not split, by
  default** (3.13).  A lower reduced chi-squared does not make a pair
  physical: negative radii and coincident spheres have been accepted.
- **A robust fit cannot be judged by `split_redchi`.**  Its reduced
  chi-squared is computed from the robust cost: 1.2 to 1.4 for two overlapping
  spheres, for which least squares gives 6 to 7.
- **A fit on a growing radius does not help large spheres.**  Fits on the
  pixels within 25, 40, 60, 85 and 120 pixels, and then on all, succeeded in
  52% of cases from `DEEstimator` (48% for a single fit), and did no better
  than a single fit from displaced true values.
- **All of CATCH's starting points are tried.**  Fitting only the best, or
  choosing by the reduced chi-squared, loses fits above 2 um.

## Applications

- **`lmtool` uses the value that is typed** (2026-12-27).  The slider follows
  it, to the nearest of its steps, and never writes a rounded value back.
- **`lmtool` fits one particle at a time.**  The analysis of a video belongs
  in an application of its own, downstream of pylorenzmie as CATCH is.
- **Signals connect to `@Slot` methods** (2026-12-27), as in QVideo, and not
  to plain methods or lambdas.  `tests/test_slots.py` checks it.
- **PySide6 is experimental** (2026-12-27); PyQt6 and PyQt5 are supported.
  It crashes or hangs in QVideo and here, and the maintainer does not use it.
  Its CI job stays, and does not fail the workflow.  A user who needs it
  would reopen the question.
- **pylorenzmie does not train a localizer.**  `Localizer` is an algorithm;
  CATCH has the trained one.

- **`MotionBlur` is one class with one fit, and a prototype** (2026-12-30).
  Detection, velocity and exposure time all follow from the displacement in one
  hologram.  It starts from Dixon, Cheong and Grier, *Opt. Express* **19**,
  4393 (2011), and replaces their empirical scale `v_0` by the contrast of a
  fringe averaged over a straight path, whose scale is known.  It works with
  `L^2`, whose errors average to zero.  Fitting the pixels, and not values
  interpolated onto circles, matters: with noise of 0.033 the scatter of `L^2`
  is 1.9 and not 8 to 10 pixels^2, and the center is right to 0.016 and not
  0.5 pixels (64 simulated 1 um spheres of polystyrene, 0.12 um/pixel).  3
  pixels are detected in 98% of single holograms; above 12 pixels `L^2` is too
  large (12% at 20).
- **The part that is not motion is measured, not assumed to be zero**
  (2026-12-30).  In a recorded flow (151 holograms of 26 particles, from 60 to
  230 pixels a frame) `L^2` along the flow is about 10 pixels^2 at every speed,
  so it is not motion, and the exposure time is below 0.35 ms.  Its cause is
  not known.  Vibration is unlikely, because the microscope is on a floating
  table, and so is the size of the light source, whose effect would grow with
  the height.  What would confirm the class: recordings of one flow with two or
  three known exposure times.

## What has been measured

The times depend on the hardware and on the versions of the libraries.
`tools/benchmark_fits.py` measures them again.

### Speed

- **Numba**: about 4 times faster than NumPy on one thread, and 10 to 20 times
  on a machine of ten cores.
- **Numba, the hologram without an array of the field** (2026-12-27, M1 Pro,
  radius 0.75 um, against the intensity of `field()`).  `field()` itself is up
  to 2% slower for sharing its code with the second kernel.

  | pixels | fit, 10 threads | fit, 1 thread | hologram, 10 threads |
  | --- | --- | --- | --- |
  | 4,096 | 1.14 times faster | 1.04 | 1.21 |
  | 40,000 | 1.36 | 1.03 | 1.38 |
  | 262,144 | 1.21 | 1.03 | 1.33 |

- **Numba, the phase of the aberrations in the kernel** (2026-12-27, the same
  machine and sphere, against the mask of `Aberrated`, 40,000 pixels).

  | aberrations | fit, 10 threads | fit, 1 thread | hologram, 10 threads |
  | --- | --- | --- | --- |
  | none | 1.39 times faster | 1.04 | 1.39 |
  | spherical, fitted | 1.69 | 1.05 | 1.82 |
  | all six | | | 2.31 |

- **Fit of one sphere to a whole image**, TITAN RTX and Intel i7-6700K (torch
  2.15, Triton 3.9, CuPy 14.2, CUDA 13.2), with the solver of scipy:

  | pixels | Numba | CuPy | CuPy, double | Torch |
  | --- | --- | --- | --- | --- |
  | 4,000 | 20 to 30 ms | the same | | the same |
  | 90,000 | 350 ms | 84 ms | 145 ms | 165 ms |
  | 1 million | 3.6 s | 0.94 s | 1.1 s | 1.1 s |

- **The same with the solver on the GPU** (`'device'`):
  - CuPy takes 25 ms for 40,000 pixels, 54 ms for 260,000 and 0.18 s for a
    megapixel (44, 96 and 260 ms with the robust loss).  That is 2 to 5 times
    faster than with scipy (3.5 to 7.7 for the robust loss) and 10 to 22 times
    faster than Numba.
  - Torch is 4 to 6 times faster than with scipy (9 for the robust loss) and 7
    to 23 times faster than Numba.
  - Neither is faster for 10,000 pixels or fewer.
- **Apple M1 Pro** (Metal): the GPU solver takes 17 ms for 40,000 pixels and
  89 ms for 640,000, which is 3 times faster than scipy at the larger size and
  100 times faster than Numba.  With scipy, Torch is 2 to 3 times faster than
  Numba above about 25,000 pixels.
- **One hologram of a megapixel** with CuPy takes 1.6 ms in single precision
  and 15 ms in double.
- **A call of the Triton kernel** is bound by its launch, not by the sum:
  0.4 ms for 201 x 201 pixels, and 0.5 ms for 512 x 512.

### Accuracy

- **Single precision**, for radii of 0.5 to 5 um at heights of 100 to 700
  pixels: the worst error in a hologram is 3e-6 to 7e-6 in the median, about
  1e-4 for a few um above 200 pixels, and 3e-3 at worst, for a sphere that
  nearly touches the focal plane.  Before the phase was taken out of the
  recurrence and the angular functions recurred on 1 - cos(theta), it was up
  to 0.1 at 5 um.
- **Uncertainties from the GPU solver** agree with those in double precision
  to 0.4%.  They come from central differences; forward differences were off
  by 5% at 3 um.
- **`CATCHAnalyzer` with all of its starts**, 400 simulated spheres: the radius
  is within 5 nm for 88%, against 79% from the first start, in 2.5 times the
  time.

### Large spheres (2026-11-15 and 2026-12-08)

Simulated holograms of 201 x 201 pixels with 2% noise, 0.5 to 5 um, `z_p` of
150 to 600 pixels.  A fit succeeds if the radius is within 5 nm of the truth,
which goes with a reduced chi-squared below 1.1.

- **The start is the problem, not the solver**: from inside the valley a fit
  recovers the truth to under 1 nm, and different solvers end in the same
  minima.  At 3 um the cost has a minimum every 15 to 30 nm in `a_p`, and the
  valley of the truth is about 12 nm wide.
- **Width of the basin**, for 2 um and more, with `z_p`, `a_p` and `n_p` all
  displaced: 88% succeed at 0.5%, 68% at 1%, 42% at 2% and none at 5%.
  Spheres of 0.5 and 1 um always fit from 2%.
- **Estimators**, with `n_p` unknown (180 fits): `DEEstimator` 48%,
  `Estimator` 38%, a scan of `n_p` from `Estimator` 28 to 36%.  At 5 um all
  are near 20%.
- **Narrow bounds help a lot**: 8 of 8 at 3 and at 5 um, with `z_p` of 150 to
  450 pixels, `a_p` of 0.5 to 6 um and `n_p` of 1.3 to 1.8.
- **`Estimator` cannot estimate `n_p`**, and needs to be told it: 29 of 45
  fits succeed at 2 to 4 um with the true index, and 5 of 45 with the default.

### Limits and population of the default search (2026-12-28)

`DEEstimator` searched radii of 0.25 to 10 um and indexes of 1 to 3 with
`popsize=10`.  159 simulated spheres (0.3 to 4 um, index 1.4 to 2.6, `z_p` of 80
to 600 pixels, 151 x 151 pixels, 2% noise), the same for each setting, with a
reduced chi-squared below 1.2 for a good fit:

| limits | `popsize` | good fits | up to 1.5 um | 1.5 to 4 um |
|---|---|---|---|---|
| 0.25 to 10 um, 1 to 3 | 10 | 106 | 66 of 80 | 40 of 79 |
| 0.25 to 5 um, 1.3 to 2.7 | 10 | 108 | 64 | 44 |
| 0.25 to 5 um, 1.3 to 2.7 | 20 | 130 | 74 | 56 |

- **The population matters, the limits by themselves hardly do.**  The default
  is the last row.  An estimate takes 0.5 s, not 0.3 s.
- On the two recorded spheres of `image0010.png`, the first row gives 4 wrong
  fits of 60 and the last none of 80.
- The better of two searches has a good fit for 128, 128 and 146 spheres.
- Pairs and `RadialEstimator` share the limits and keep `popsize=10`: they were
  not measured.
