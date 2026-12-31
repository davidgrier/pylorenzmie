# analysis

The pipeline that finds particles in a hologram and fits them: localize,
estimate, optimize.

- `Hologram.py` holds an image with its coordinates and its saturated
  pixels, and `Mask.py` and `RadialMask.py` choose the pixels that take part
  in a fit.
- `Localizer.py` finds the features in a frame, and `CellLocalizer.py` those
  of cells, whose boxes need another measure.
- `CATCHAnalyzer.py` finds them and estimates them with the neural networks
  of the optional package CATCH.
- `Estimator.py`, `DEEstimator.py`, `RadialEstimator.py`,
  `MLPEstimator.py` and `PairEstimator.py` estimate starting values
  (`BaseEstimator.py` is their base class).
- `CapsuleEstimator.py` fits the shape and pose of a rod-like cell (a
  `Spherocylinder`) in stages and measures how well the sign of its tilt is
  determined, and `CapsuleTracker.py` follows a cell through a sequence of
  frames.  Both need Numba.  `FastCapsuleEstimator.py` fits a cell that
  scatters weakly in a fraction of a second, and `CellAnalyzer.py` uses it to
  measure every cell in every image of a movie.  `_capsuleform.py` is the
  part of the fast fit that Numba compiles.
- `Optimizer.py` refines them with the least
  squares of scipy, Levenberg-Marquardt by default, or with `broyden.py`,
  which updates the Jacobian instead of recomputing it.  `devicelm.py` is a
  least-squares solver for a model that is computed on a GPU, which
  `cupyOptimizer.py` and `torchOptimizer.py` (both subclasses of
  `DeviceOptimizer.py`) use with the method `'device'`.
- `RadialOptimizer.py` makes the same fit for one sphere, with all the
  pixels and in a fraction of a second, from several starts.
  `_fieldlines.py` is the part of it that Numba compiles.
- `Feature.py` bundles one particle, `Frame.py` a whole image, and
  `Trajectory.py` links frames in time.  `pair_grouping.py` groups
  features that overlap, when a `Frame` is asked for pairs.
- `MotionBlur.py` measures how far a particle moved during the exposure from
  the blurring of its hologram, and from that its speed or the exposure time.
  It is a prototype, based on Dixon, Cheong and Grier, *Optics Express*
  **19**, 4393 (2011).
- `mlp_estimator.npz` is the trained network of `MLPEstimator`; retrain
  it with `tools/train_mlp_estimator.py`.

Update this file when the role or contents of the directory change.
