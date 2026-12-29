Tracking every cell in a movie
==============================

:class:`~pylorenzmie.analysis.CellTracker.CellTracker` measures every rod-like
cell in every image of a holographic movie, and links the measurements into
tracks.  You describe the microscope.  The tracker finds the cells, and
measures the position, orientation, size and refractive index of each.

To do this without writing a script, use **Track All Cells** in
:doc:`ecolitool`.

.. code-block:: python

   from pathlib import Path
   from pylorenzmie.analysis import CellTracker
   from pylorenzmie.theory import Instrument

   if __name__ == '__main__':
       instrument = Instrument(wavelength=0.640,         # in vacuum [μm]
                               magnification=0.173,      # [μm/pixel]
                               n_m=1.3315)               # water
       tracker = CellTracker(instrument)
       tracks = tracker.analyze(sorted(Path('movie').glob('*.png')))
       tracks.to_csv('tracks.csv')

To try it, download :download:`six recorded images <tutorials/ecoli_movie.zip>` of
swimming *E. coli* (3 MB), unpack them beside the script, which makes the
folder ``movie``, and run the script as it is.  The settings above are those of
the microscope that recorded them.  It takes from ten seconds to a minute, and
``tracks.csv`` then has five cells, each in all six images.

The guard ``if __name__ == '__main__':`` is needed in a script, because the
images are shared among several processes, each of which imports the script.
Use ``workers=1`` to do without them.

Images can be the names of files or arrays, in the order in which they were
recorded.  File names must sort in that order: ``image0010.png`` follows
``image0009.png``, but ``image10.png`` comes before ``image9.png``.

The table
---------

``tracks`` is a :class:`pandas.DataFrame` with one row for each cell in each
image:

================================ ===========================================
``frame``                        Index of the image, from 0
``particle``                     Number of the cell, the same in every image
``x_p``, ``y_p``, ``z_p``        Position [pixels]
``theta``, ``phi``               Tilt out of the plane, and azimuth [rad]
``a_p``, ``l_p``                 Radius, and length without the caps [μm]
``n_p``                          Refractive index
``unexplained``                  Fraction of the pattern that is not fitted
``dchi2``                        Evidence for the sign of the tilt; negative
                                 where the neighboring images outweigh it
================================ ===========================================

The spherical aberration of the microscope is in ``tracks.attrs['spherical']``.
Multiply positions by the magnification to convert them to micrometers.

How it works
------------

1. **Calibrate.**  Cells in a few images are fitted together with the spherical
   aberration.  The aberration belongs to the microscope, so the value on
   which the cells agree is used from then on.
2. **Find.**  Each image is refocused at a series of heights
   (:doc:`reconstruction`).  A cell is where the light comes to a bright
   focus.
3. **Fit.**  Each cell is fitted, brightest first, and its pattern is
   subtracted before the next one is fitted.  Overlapping patterns are
   separated in this way.
4. **Link.**  Measurements in successive images are joined into tracks.
5. **Refine.**  One image often cannot distinguish a short cell from a tilted
   one.  The tracker combines all of the images of a cell to obtain one shape,
   and then fits each pose again with that shape.  It also looks again for
   cells that were missed along the way.

Settings
--------

``reach``
   How far a cell can move from one image to the next, in micrometers, beyond
   what its previous step predicts.  Increase it for fast cells or a slow
   camera.

``limit``
   Fits that leave more than this fraction of the pattern unexplained are
   rejected.  Increase it if faint cells are missed, and decrease it if things
   that are not cells are accepted.

``normalizer``
   How to divide out the background.  By default, each image is divided by its
   median, which suits even illumination.  With a recorded background, use
   ``Normalizer('reference', reference=background)``.

``spherical``
   Supply the aberration if you know it from an earlier movie.  This saves
   time, and helps when a movie has few cells.

Limitations
-----------

* Cells are modeled as rods with round ends that do not bend or grow.  Cells
  that are dividing, or stuck to each other, are not described well.
* A cell that points along the optical axis is hard to measure in one image.
  Its shape comes from images in which it is tilted less.
* Two cells that pass within about 1 μm of each other can exchange numbers.
* Cells must be at least 5 μm above or below the focal plane.
* Scattering must be weak, as it is for bacteria in water.
