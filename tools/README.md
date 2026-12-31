# tools

Scripts that make files shipped with the package or its documentation, and
benchmarks.  They are run by the maintainer, not imported.

- `train_mlp_estimator.py` trains the network of
  `pylorenzmie.analysis.MLPEstimator` and writes
  `analysis/mlp_estimator.npz`.  It caches its synthetic training set
  in `tools/mlp_training_data.npz`, which git ignores.
- `make_splash.py` renders `lmtool/splash.png`, the hologram on the
  splash screen of `lmtool`.

- `make_screenshots.py` draws the pictures of `lmtool` and `ecolitool` in the
  documentation.  Run it after a change to a window.

- `make_ecoli_examples.py` renders the synthetic holograms of rod-like cells
  in `docs/tutorials/ecoli_*.png` that `ecolitool` opens, with the truth of
  each cell in the script and in `docs/ecolitool.rst`.

- `benchmark_tracks.py` scores `CellAnalyzer` on a simulated movie of swimming
  cells: how many are found, false or lose their number, and the errors.
  It takes about a minute.

- `make_reconstruction_figures.py` draws the figures of
  `docs/reconstruction.rst`, in `docs/images/`: a recorded cell and a
  simulated aggregate.

- `make_motionblur_figure.py` draws the figure of `docs/motionblur.rst`, in
  `docs/images/`: a simulated sphere that moves during the exposure, and how
  well `MotionBlur` measures it.

- `benchmark_cells.py` scores the analysis of rod-like cells on simulated
  cells and microscopes: how many are found, how many fits are right, and how
  many are wrong with a good chi-squared.  Run it before and after a change
  to `CellLocalizer` or `CapsuleEstimator`, which must not be judged by the
  few recorded frames alone.  It makes no file, and takes about five minutes,
  or a few seconds for `FastCapsuleEstimator` (`--fast`).

- `benchmark_fits.py` times the fit of a sphere on the processor and on each
  GPU backend that works (CuPy, Torch), with the solver of scipy and with the
  solver that runs on the GPU, and prints how well the fits agree.  It makes
  no file; what `docs/quickstart.rst` says about speed comes from it.  Run it, and
  put the versions it prints beside any number that you publish.

Anything that is only a scratchpad belongs in `devel/`, which git ignores.
