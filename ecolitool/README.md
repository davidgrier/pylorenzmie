# ecolitool

`ecolitool`, the interactive program for fitting holograms of rod-like
cells such as E. coli with the model of a spherocylinder.  It is the
program of `lmtool` with another model, and it is started by the
`ecolitool` command or `python -m pylorenzmie.ecolitool`.  Like `lmtool`,
this directory is a package without an `__init__.py`.

- `EColiTool.py` is the main window, a subclass of `LMTool`, with the table
  of cells and the Flip Tilt action.
- `EColiWidget.py` and `EColiWidget.ui` are the panel of parameters:
  the shape (`a_p`, `l_p`, `n_p`) and orientation (`theta`, `phi`) of the
  cell, with `parameters.py` for the ranges.
- `tasks.py` runs the estimate, the fit of `FastCapsuleEstimator` and, if
  that is poor, one with the full model, in a thread.
- `tracking.py` follows a cell through a sequence of image files, in a
  thread, for the Track Cell action, and fits its shape to several of them,
  for Refine Shape.  For Track All Cells it runs `CellAnalyzer`, which finds
  and follows every cell.
- `launch.py`, `arguments.py` and `__main__.py` start the program, with
  the splash screen and the exception hook of `lmtool`.  Without a file they
  open `ecoli.png` of `utilities/data`, with the settings beside it.

The literature that the model and the fits follow is listed at the end of
`docs/references.rst` and in the docstrings of `theory/_tmatrix.py`,
`theory/TMatrixLorenzMie.py`, `analysis/CapsuleEstimator.py`,
`reconstruction/RayleighSommerfeld.py` and
`analysis/CapsuleTracker.py`.

Update this file when the role or contents of the directory change.
