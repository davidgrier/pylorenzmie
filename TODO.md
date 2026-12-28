# TODO

Open work only.  What has been decided, tried or measured is in
[DECISIONS.md](DECISIONS.md), and what has been done in
[CHANGELOG.md](CHANGELOG.md).

## normalization

- [ ] **Background estimation from the hologram itself** (the biggest obstacle
      to analysis: features are hard to see and to fit until the background is
      normalized away, and a blank frame or a long sequence is often not
      available). A benchmark of the real blank frame in `docs/tutorials`
      multiplied by simulated Lorenz-Mie spheres showed:
      the blank frame is dominated by a fixed pattern (about 24% rms below 25
      pixels, against 8% pixel noise), so smooth backgrounds (median, Gaussian,
      polynomial) leave 28-50% error; with them `Localizer` finds 110-150 false
      particles and fits lose a factor 10-30 in precision; the `'filter'` method
      (51-pixel median filter) is the worst for size and index, worse than the
      scalar median. The model can remove the particles, which a frame cannot
      do alone. Plan:
      1. an FFT **template-bank detector** (matched filter with model holograms
         over height, size and index): found both test particles at 58 and 15
         sigma within 1 pixel, against a pattern floor of 10 sigma; it feeds
         `Estimator` with centers, which `DEEstimator` currently takes from the
         box;
      2. a **`BackgroundEstimator`** with `update(frame)`: detect, fit, divide
         the particles out, and average recursively with a smooth gain for
         drift. Fit-and-divide alone recovers the background to 3.5% rms (smooth:
         36%); averaged over 8 frames of particles that move only 15-80 pixels
         per frame, 1.2-1.3% (temporal median: 2.0-3.2%), and fits then match
         those with the true background;
      3. `Normalizer(method='model')` that uses it, and a documentation note
         about `'filter'`.
      A frame normalized with a background estimated from itself reproduces the
      model, so the single-frame estimate does not improve that frame's own
      fit. Whitening the fit residuals by the pattern spectrum made the fits
      worse in a first test. Not yet tested: drift, particles that are missed
      or not spheres, a low-rank (PCA) library of instrument backgrounds, a
      joint fit with a smooth gain.
- [ ] **Learned methods for the background problem**: (a) train the CATCH-style
      detector and estimator on simulated holograms multiplied by real blank
      frames, so that the network learns to ignore the pattern; (b) a
      learned prior for the background (PCA first, then a VAE or a Gaussian
      process) from the group's blank frames, inside the fit-and-divide scheme;
      (c) amortized inference of the particle parameters with uncertainties,
      marginalized over real background patches. Keep the physical model for
      the final fit. See the CNN item under `ml`.

- [ ] **Camera gamma and hologram contrast** (idea, 2026-11): adjust the
      camera's gamma to make better use of its gray levels, for example to
      resolve dim parts of the field.  `Normalizer` takes the counts above the
      dark count to be proportional to the intensity, so the hologram and the
      background must be linearized first: measure how the camera applies its
      gamma and dark offset, and compare noise, quantization and saturation
      across settings (see also gamma correction under `lmtool`).

- [ ] **Temporal background estimation**: connect `VMedian` to `Normalizer` as a
      `'running'` method. For video data, `VMedian` already accumulates the
      per-pixel temporal median across frames; when particles diffuse, each pixel
      alternates between seeing a particle and seeing clear background, so the
      temporal median converges to the background. Expose this as
      `Normalizer(method='running')` that wraps a `VMedian` instance, updates it
      on each `__call__`, and uses the current running estimate as the reference.
      This is the most reliable single-image-source background method available
      and requires no dedicated reference frame.

- [ ] **Faster single-image background estimation**: replace or supplement the
      `'filter'` method (51-px median filter; slow on large images) with a large
      Gaussian blur or a low-degree 2D polynomial fit. Both are significantly
      faster, handle illumination gradients robustly, and do not leak fringe
      structure into the background estimate when fringe spacing is coarse.
      Gaussian blur: `scipy.ndimage.gaussian_filter(image, sigma=25)`.
      Polynomial fit: `numpy.polynomial.polynomial.polyfit2d` on a downsampled
      version of the image, then evaluate on the full grid.

## pipeline

- [ ] **Automated video analysis pipeline**, probably an app of its own,
      downstream of pylorenzmie as CATCH is, rather than part of `lmtool`.
      A Claude session examines a video with diagnostic tools (intensity and
      noise over time, native-resolution views, trial normalizations,
      detections, trial fits), asks for what it cannot infer (instrument
      parameters, dark count), and writes a *recipe* (normalization,
      instrument, estimator and optimizer settings) that the user approves.
      Ordinary code then runs the recipe on every frame, so the analysis is
      reproducible.  Check a recipe on frames it was not tuned on, and for
      physical plausibility, not only reduced chi-squared.  The diagnostics
      and the background estimation (see `normalization`) belong in
      pylorenzmie and are useful without it.  First test the idea in a coding
      session, on videos whose right processing is known.
- [ ] Particles that hardly move (microrheology, optical tweezers), where a
      running median fails: investigate a joint multi-frame fit with an
      unknown background at every pixel (it cancels in frame ratios), and a
      prior that uses the symmetry of the hologram of a sphere (only the
      azimuthal harmonics 0 and 2 about its center).  Compare with the
      fit-and-divide estimator under `normalization`.  Not yet tested.

## lmtool

- [ ] Batch mode: run Estimator and Optimizer on every candidate and collect
      the results in one table
- [ ] Estimation feedback: show before/after parameter values in the status bar
      so the user can judge whether the estimate is reasonable before optimizing
- [ ] A test of a fit through the window with a GPU backend (`run_fit` was
      checked by hand on MPS)
- [ ] Gamma correction support
- [ ] TOML config file for persistent user preferences

## theory

- [ ] `Cluster` and `Dimer`: review and bring up to production quality
- [ ] `torchLorenzMie`: run `pytest tests/test_torchlorenzmie.py` on ROCm and
      Intel hardware.  Metal and CUDA (a TITAN RTX, torch 2.15, Triton 3.9)
      pass, `torchLorenzMieBatch` included
- [ ] `torchLorenzMie`: speed up the Triton kernel as the Metal one was
      (precomputed partial-wave constants, displacement formed in the kernel,
      intensity formed in the kernel, aberration phase in the kernel).
      Measured on a TITAN RTX after the single-precision port: `field()`
      takes 0.4 ms for 201 x 201 pixels and 0.5 ms for 512 x 512, and
      `hologram()` 0.6 and 0.8 ms; a call is bound by launch and host
      overhead, not by the kernel, so these constants would not help until a
      call does more per launch (a batch does)
- [ ] `Instrument.polarization` in `cupyLorenzMie` and the Triton kernels, which
      refuse a value other than 0: the amplitudes take the azimuth from the
      polarization, as in the Metal kernel.  Needs CUDA hardware to test.
- [ ] Missing pixels in `MLPEstimator`: its estimate is NaN if the crop has
      one, because the azimuthal average takes them in
- [ ] `LayeredSphere`: estimators that start a layered sphere (the effective
      sphere has the core radius plus about half the shell), lmtool controls
      for the shell, the effective-sphere-to-shell calibration for thin
      coatings, shared shell parameters across a population, and more than
      one shell.  Prototype and numbers: the local `devel/layered/`.
- [ ] Absorbing particles: the model works (complex index, validated against
      Bohren-Huffman) and a free `k_p` is recovered on simulated holograms, but
      `Optimizer` and `lmtool` hold `k_p` fixed and no estimator estimates it, so
      an absorbing sphere is silently fitted as non-absorbing (radius biased by
      tens of nm at k = 0.01).  Free `k_p` with a lower bound of 0
      (`Optimizer.bounds`), estimate it, test and document; validate on real
      absorbing particles.
- [ ] Near-field E and H maps: expose the full near-field spatial distribution
      around a sphere as explicit output alongside `field()` and `hologram()`.
      Relevant for optical trapping force calculations and near-field imaging.
      miepython v3.1+ provides a validated reference implementation.
- [ ] Differentiable forward model: complete `torchLorenzMie` with autograd-
      compatible Mie coefficients (all ops in PyTorch, no NumPy calls; the Metal
      and Triton kernels are hand-written and not differentiable), enabling
      gradient-based optimizers (Adam, L-BFGS), direct backprop into CNN training
      loops, and physics-informed neural network integration. PyMieDiff
      (APL Photonics 2026) demonstrates the pattern for layered spheres.

## precision

- [ ] **Single-precision pipeline**: investigate whether the full pipeline
      (hologram generation, fitting, estimation) can run in float32 rather than
      float64. Single precision halves memory bandwidth and is natively fast on
      consumer GPUs (and on Apple Silicon). Key questions: does LM convergence
      degrade? Are Mie coefficient accumulation errors acceptable at float32?
      The torch backend already uses float32/complex64 internally; the numpy
      path uses float64 throughout, and cupy has both. A natural starting point is to add a
      `dtype` parameter to `LorenzMie` and benchmark fit quality vs. speed.
      The accuracy of the kernels has been measured (`DECISIONS.md`).

## optimizer

- [ ] **Fits of spheres above 2 um end in local minima**, because no
      estimator starts them within 1 to 2% in every parameter at once
      (`DECISIONS.md`, "What has been measured").  Not yet tried: a start
      from a coarse grid in `a_p` and `n_p`, a multi-start in `a_p` at the
      width of the valley, a fit that begins with a smoothed image,
      `DEEstimator` on the whole image, tighter default bounds, real data of
      large spheres, and a warning when the reduced chi-squared is far above
      1.  Not understood: why `RadialEstimator` fails for 2 of 8 holograms of
      0.5 and 1 um spheres, whose starting values are within 1%.
      `DEEstimator` returned `n_p = 2.65` for one real feature
      (`image0400.png`, reduced chi-squared 9.6), an unphysical solution that
      a bound on `n_p` would reject.  Scripts: `devel/fit-failures/`.

- [ ] `torchOptimizer` on Apple (MPS): compare the uncertainties, which now
      come from central differences, with those of Numba
- [ ] `torchOptimizer` on Intel (XPU) and ROCm: not run.  Run
      `tests/test_torchoptimizer.py` and `tests/test_torchlorenzmie.py` on the
      hardware.
- [ ] The threshold between the GPU solver and scipy (`auto_threshold`,
      20,000 pixels) is measured on an M1 Pro, and for CUDA only at 10,000
      (no gain) and 40,000 (gain): measure CUDA at 15,000 to 30,000.
      `Frame` has no setting of its own for the solver.
- [ ] Device solver: bounds (a projection or a transform of the
      parameters), other losses, `LayeredSphere`, clusters and aberrations
      are untested; the benchmark has spheres of 0.5 to 3 um only.
- [ ] Global optimizer stage: add `method='cmaes'` or `method='basin'` options
      to `Optimizer` (wrapping `scipy.optimize.differential_evolution` or
      `basinhopping`) as a coarse-to-fine strategy before LM refinement. Improves
      convergence for poor initial estimates (weak signal, crowded samples).
      HoloPy ships CMA-ES for the same reason.
- [ ] Bayesian posterior estimation: integrate `emcee` (or `dynesty`) as an
      alternative to least-squares so that `Optimizer` can recover the full
      posterior distribution over particle parameters, not just a point estimate
      with χ²-derived error bars. Full posteriors are qualitatively more useful
      for polydisperse or weakly-constrained fits. HoloPy's `emcee` backend is
      the reference design.
- [ ] Random-subset fitting: benchmark and document the `Mask(fraction=...)` +
      `Optimizer` pipeline as an explicit acceleration strategy. HoloPy reports
      >100× speedup fitting tens of pixels vs. a full frame at acceptable accuracy
      cost. The mechanism already exists in pylorenzmie (`Mask` now selects an
      exact number of pixels and takes a `seed` for reproducible fits); what is
      left is to benchmark and document it, and to expose it as a first-class
      option in `Feature` and `Frame`.

- [ ] Joint fitting of several particles in one image (a shared model and
      one residual vector), as used for the Snyder-Grier holograms in the
      aberration study

## detection

- [ ] **The default search of `Frame` and `Feature` sometimes finds a particle
      that is nothing like the real one.**  4 of 60 fits of the two spheres of
      `image0010.png` (radius 1.2 um) ended at radii from 0.2 to 12 um, with a
      reduced chi-squared of 7 to 27 where the others have 4.  With `z_p` from
      50 to 1000 pixels, `a_p` from 0.25 to 3 um and `n_p` from 1.34 to 1.8,
      none of 50 did, and with `popsize=20` and the default bounds none of 50,
      in twice the time.  The quickstart says to set bounds.  Decide between
      narrower default bounds and another search when the fit is poor.

- [ ] **Revisit `Localizer`.** It finds only one of the particles in a
      PS/silica image (`PS_silica.png`) that has several, and many false
      candidates in a noisy one (`maxfeatures` ranks them and limits the cost;
      it does not decide what is a particle). The circle transform with
      `trackpy.locate` and one `diameter` for all sizes is the likely limit;
      look at multiscale detection, a threshold on `mass`, and verification by
      a radial profile or a template bank (see the background-estimation item).

- [ ] `Localizer`: `trackpy` returns many false candidates for weak or noisy
      particles (twelve in a synthetic test image of one particle at z = 600
      pixels); add a mass/contrast threshold or a verification step (for
      example, require a minimum number of ring crossings in the radial profile)

- [ ] **`CapsuleEstimator` on real cells.**  `utilities/data/ecoli.png` is the
      first of six frames of swimming cells (0.64 um, 0.173 um/pixel, water),
      fitted with a spherical aberration of 2 (see `DECISIONS.md`).  Open:
      - The coefficient: 1.9 to 2.5 for six of eight cells in regions of 60
        and 80 pixels, 1.2 to 1.5 for the cell near (700, 810) in both frames.
        See whether it is one number for the microscope or changes with depth.
      - The size has not been compared with another measurement.  It is
        repeatable: one shape for each of four cells, fitted to the even and
        to the odd frames, agrees to 0.05 um in `a_p`, 0.11 um in `l_p` and
        0.005 in `n_p`, and fits as well as a shape for each frame.  An error
        that is the same in every frame, as from the spherical aberration,
        would not show.
      - The orientation of the two short cells (`l_p` of 1.1 to 1.4 um) turns
        by more than 1 rad between frames.  The data ask for it: no other
        orientation fits nearly as well, and the inner and the outer rings,
        fitted apart, mostly agree on `phi`.  Whether cells wobble that fast
        depends on the time between frames, which is not known.  Fitted
        apart, the rings disagree on the size of `theta`.
      - The estimate of `docs/tutorials/ecoli_endon.png` stops at a reduced
        chi-squared of 1.9, with a radius that is 3% too small, though the
        model that made the image is the one that is fitted.
      - What is left of the residuals: three fits of eight have a reduced
        chi-squared of 2.1 to 2.4 at the noise of their regions, and
        `ecolitool` calls those fits poor.
      - The regions of `CellLocalizer` (81 to 107 pixels here) reach the marks
        that the background subtraction leaves beside the cells, and make an
        estimate with `CapsuleEstimator` slow: one took more than 110 s at 80
        pixels.
      - Estimate and Track Cell of `ecolitool` do not model a neighbor within
        the region, up to 15 um away, as `CellTracker` does.  The length and
        tilt are unreliable for a cell seen nearly end-on in one image.
      - `CellTracker`: use it on a long recorded movie, and compare its
        orientations with another method.
      - Speed of `CapsuleEstimator` where the spherical aberration is far from 0, where the search
        starts: the fits crawl along a valley in which it trades against the
        height, for 2 to 4 minutes (cells 0, 21, 28 and 210 of
        `tools/benchmark_cells.py`).  Freeing it in the first stage, scaling
        by the Jacobian, and fitting it to the effective sphere did not help.
- [ ] **The sign of the aberrations below the focal plane.**  For `z_p < 0`,
      `Distorted` and `Aberrated` agree only if the coefficient changes sign
      (all five aberrations, spheres and rods).  A phase in the pupil of a lens
      agrees with `Aberrated` for spherical aberration.  Below the plane a ray
      reaches the image on the other side of the particle, so the generators
      of `Distorted` lack a sign of `z_p`, and the odd terms of `Aberrated`
      (coma and distortion) probably do too.  Settle it with the operator
      formalism before changing either.

## ml

- [ ] CNN characterization (CATCH revival): re-implement the CATCH compact CNN
      (Altman & Grier 2020/2023) in PyTorch. Input: normalized 201×201 hologram
      crop. Output: a_p, n_p, z_p. Train on synthetic holograms from the existing
      forward model. Couple to `Localizer` as a drop-in replacement for
      `Estimator`, and use CNN predictions as initial conditions for LM
      refinement. The original TensorFlow 2.2 / Darknet implementation is defunct;
      a PyTorch rewrite would be maintainable and integrate with `torchLorenzMie`.
- [ ] `CATCHAnalyzer` with all of the starting points of CATCH: test on real
      data.  `lmtool` still uses the first start, and there is no measure of
      ambiguity (CATCH's `nsolutions`) and no preference for `n_p` <= 1.8 as
      in CATCH's `select`.
- [ ] Size of the boxes of a `CATCHAnalyzer`: the cutoff compares fringes
      with the pixel noise, but what favors small boxes on real holograms is
      what the model lacks (background structure, say).  With the minimum of
      5 rings it does as well as fixed boxes of 5 on silica spheres, and
      uses 10 on very clean simulations; in noisier white-noise simulations
      10 rings are better.  Consider a criterion that measures the
      background; test on cleaner and on larger particles.
- [ ] A robust fit reports a smaller reduced chi-squared than a least-squares
      fit, so `Frame(split_redchi=...)` cannot be used with robust fits (two
      overlapping spheres: 1.2-1.4 robust, 6-7 least squares).  Pair
      splitting would need a threshold and trial fits suited to both.

## tests

- [ ] `test_sphere.py`: spot-check Mie coefficients against published
      reference data (tables of Bohren and Huffman), not only against the
      Bessel functions

## review (2026-11)

Open findings of the review of the code base.

- [ ] **Pair-split rule** (`Frame._split`): a pair is accepted when its
      reduced chi-squared is lower than the single fit's, with no margin, and
      with no test that it is physical: negative radii, radii of tens of
      micrometers and coincident spheres have been accepted.  Splitting and
      the grouping of overlapping boxes are off by default since 3.13.
      Each trial is limited to 100 evaluations (checked on one noiseless
      pair only).
      After the unit fix both features of `image0010.png` become pairs
      (3.6 to 2.6 and 3.9 to 2.8), which may be overfitting.  Decide a margin
      (or an F-test) and look at how many splits survive on the test images.
- [ ] The Triton kernel exists twice (`_tritonkernel.py` and
      `torchLorenzMieBatch.py`, about 100 lines); unify with CUDA hardware to
      test it.  The two kernels have no type annotations (`@triton.jit` reads
      them).
- [ ] The macOS GUI job hung once (the stack was in `LMTool._onCurrentParticle`
      during the event loop) and has not since; a stuck test now ends the run
      after five minutes with the stacks of its threads.  Watch the next runs; the `TaskRunner` fix
      (a worker destroyed in its thread while the main thread held the GIL)
      may be the cause.

## infrastructure

- [ ] CI cannot test GPU code (no CUDA or Metal on hosted runners); the torch
      tests need an occasional run on real hardware

## PySide6 (experimental, low priority): a hang when the tests end

- [ ] With PySide6 on macOS (Python 3.14), about half of the runs of the
      `lmtool` tests never exit.  Every test has passed; the process then
      stays in the destructors of a window, in the `QGraphicsWidget`s of
      `pyqtgraph`, after `'LabelItem' object has no attribute
      '_previousGeometry'`.  Find out whether closing `lmtool` can hang too,
      and make a small reproducer for `pyqtgraph`.
