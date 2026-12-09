# tools

Scripts that make files shipped with the package.  They are run by the
maintainer, not imported.

- `train_mlp_estimator.py` trains the network of
  `pylorenzmie.analysis.MLPEstimator` and writes
  `analysis/mlp_estimator.npz`.  It caches its synthetic training set
  in `tools/mlp_training_data.npz`, which git ignores.
- `make_splash.py` renders `lmtool/splash.png`, the hologram on the
  splash screen of `lmtool`.

- `benchmark_fits.py` times the fit of a sphere on the processor and on each
  GPU backend that works (CuPy, Torch), with the solver of scipy and with the
  solver that runs on the GPU, and prints how well the fits agree.  It makes
  no file; the timings in `docs/quickstart.rst` come from it.  Run it, and
  put the versions it prints beside any number that you publish.

Anything that is only a scratchpad belongs in `devel/`, which git ignores.
