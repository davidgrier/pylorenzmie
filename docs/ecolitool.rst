ecolitool
=========

**ecolitool** measures rod-like cells, such as *E. coli*, from their holograms.
It finds where a cell is in three dimensions, which way it points, how long and
wide it is, and its refractive index.  It can also follow one cell, or every
cell, through a sequence of images.

.. figure:: tutorials/ecolitool_image.png
   :alt: The window of ecolitool, with the hologram of a cell, a yellow outline
         of the cell, and controls for its position, shape and orientation.
   :width: 100%

   A simulated hologram of a cell.  The yellow outline shows the cell that the
   program found, as it would look from above.

ecolitool is a preview.  It has been tested on simulated holograms and on a few
recorded ones, of cells whose size was not measured in another way.  If a fit
of a real hologram looks wrong, please keep the image and the parameters, and
`report it <https://github.com/davidgrier/pylorenzmie/issues>`_.

Getting started
---------------

Install the program with its Qt binding and Numba, and start it::

    pip install "pylorenzmie[pyqt6,numba]"
    ecolitool

Without a file, it opens an example: a recorded hologram of *E. coli* swimming
in water, with the settings of its microscope.  Press **Estimate** to fit the
cell in the circle.

To analyze an image of your own:

1. **Open the image**, with a background if you have one::

       ecolitool image.png --background background.png

   Without a background the image is divided by its median, which suits even
   illumination.  The options ``--dark`` and ``--saturation`` describe the
   camera.  They are explained in :doc:`lmtool`, the program for spheres on
   which ecolitool is built.
2. **Describe the microscope.**  Set the **wavelength** in vacuum, the
   **magnification** (the size of a pixel, in micrometers) and the refractive
   index of the **medium**.  Cells are recognized by their size, so the
   magnification must be right.
3. **Choose a cell.**  The program looks for cells when it opens an image.
   **Particles → Next Particle** goes from one candidate to the next, or you
   can drag the circle onto a cell.
4. **Estimate.**  This fits the cell in a second or two.  The status bar gives
   the reduced chi-squared, and warns if the fit is poor (above 2) or if the
   sign of the tilt is not determined.
5. **Optimize**, to refine the fit with the full model.
6. **Repeat** for other cells.  **Optimization → Save Result** writes one row
   for each cell that is checked in the Particles tab.

The parameters
--------------

``x_p``, ``y_p``, ``z_p``
   The position of the center of the cell, in pixels.  ``z_p`` is negative for
   a cell below the focal plane, on the side away from the light source.  The
   hologram of such a cell has a dark center, and that of a cell above the
   plane a bright one.

``a_p``, ``l_p``, ``n_p``
   The radius, the length without the round ends, and the refractive index.
   The length overall is ``l_p + 2 a_p``.

``theta``, ``phi``
   The orientation, in radians.  ``theta`` is the tilt of the cell out of the
   imaging plane: 0 in the plane, and pi/2 along the optical axis.  ``phi`` is
   its direction in the image, from the x axis.

``spherical``
   The spherical aberration of the microscope, in wavelengths (see
   :func:`~pylorenzmie.theory.Aberrated.Aberrated`).

``polarization``
   The direction of the polarization of the light, from the x axis of the
   image: 0, or 1.571 if the camera is rotated by 90 degrees.

Spherical aberration
--------------------

Spherical aberration deserves attention, because a fit with the wrong value can
look good though the size and the height of the cell are wrong.  Estimate fits
it along with the cell.  It belongs to the microscope, so it should be the same
for every cell: when three cells agree on a value, the program offers to fix
it, which makes the other estimates faster and more reliable.  If you know the
value, set it and check its box.

The aberration acts on the light at large angles, which makes the outer rings.
The circle should therefore reach far enough: about 60 pixels at 0.17 μm per
pixel, for a cell 150 pixels from the focal plane.

How Estimate works
------------------

Estimate brings the light of the hologram to a focus
(:doc:`reconstruction`), which gives the height of the cell, its side of the
focal plane and its direction.  From there it fits the position, orientation,
shape and spherical aberration with a fast model for cells that scatter weakly,
as bacteria in water do.  Parameters of the shape and an aberration that are
fixed keep their values.

If the full model finds the result poor, as it can for a cell that is steep and
near the focal plane, Estimate goes on to fit the full model, which takes a few
seconds more.  Before it starts, it measures the noise in the circle, unless
you have set the noise.  Esc stops it.

.. figure:: tutorials/ecolitool_fit.png
   :alt: Three images: the hologram of a cell, a model that looks the same, and
         a difference without structure.
   :width: 100%

   The Fit tab: the data, the model and the residuals.  In a good fit, the
   residuals look like noise.

The sign of the tilt
--------------------

A cell tilted toward the camera and one tilted away by the same angle make
nearly the same hologram, so the data may not say which way the cell leans.
Estimate fits the opposite tilt as well, and reports how much worse it is as
``Δχ²``, the difference of the chi-squared values.  A value of 60 or more means
that the sign is determined, as for ``ecoli_oblique.png`` (40,000),
``ecoli_endon.png`` (5,000) and even ``ecoli_inplane.png`` (600), which is
tilted by 0.04 radians.  A smaller value means that it is not, and the program
says so.  The evidence vanishes for a cell in the imaging plane, whatever the
noise, and is weaker for one that is farther from the focal plane or in a
noisier image: a recorded cell can need a tilt of 0.1 radians or more.

**Particles → Flip Tilt** (Ctrl+T) swaps the orientation for the one with
the opposite tilt, the fit of the mirror state that Estimate made, and swaps
back when pressed again.

Examples with known answers
---------------------------

The `repository
<https://github.com/davidgrier/pylorenzmie/tree/master/docs/tutorials>`_ has
simulated holograms of three cells, with which you can see how well the program
does.  They were made for the optics that the program starts with when it is
given a file, with a background of 128 gray levels::

    ecolitool docs/tutorials/ecoli_oblique.png --background 128

.. list-table::
   :header-rows: 1

   * - file
     - ``a_p`` (μm)
     - ``l_p`` (μm)
     - ``n_p``
     - ``theta``
     - ``phi``
     - ``z_p`` (pixels)
   * - ``ecoli_oblique.png``
     - 0.46
     - 1.9
     - 1.385
     - 0.61
     - 0.70
     - 140
   * - ``ecoli_endon.png``
     - 0.50
     - 2.3
     - 1.390
     - 1.00
     - -0.50
     - 120
   * - ``ecoli_inplane.png``
     - 0.47
     - 1.8
     - 1.380
     - 0.04
     - -0.35
     - 110

Their spherical aberration is 0.  With the aberration fixed at 0, Estimate
finds the shape of each cell to 5% or better.

Following every cell
--------------------

**Particles → Track All Cells** (Ctrl+Alt+T) measures every cell in a sequence
of images and links the measurements into tracks.  You do not need to find or
estimate the cells first:

1. Open one image of the sequence, and set the **wavelength**, the
   **magnification**, the index of the **medium** and the background.
2. Choose **Track All Cells**, and select the images, including the one that
   is open.  They are taken in the order of the numbers in their names.
3. When it is done, the path of each cell is drawn on the image with the
   cell's number.  The cells of the open image are listed in the Particles
   tab, where you can select one, inspect its fit and optimize it.
4. **Particles → Save Track** writes one table for all of the cells, with a row
   for each cell in each image, as HDF5, JSON or CSV.  :doc:`celltracker`
   describes the columns.

To practice, download :download:`six recorded images <tutorials/ecoli_movie.zip>`
of swimming *E. coli* (3 MB) and unpack them, which makes a folder ``movie``:

1. Start ``ecolitool`` without a file.  Its example is from the same recording,
   so the settings of the microscope are right for these images: a wavelength
   of 0.640 μm, a magnification of 0.173 μm per pixel, a medium with an index
   of 1.3315 and a background of 100.
2. Choose **File → Open**, and open ``image0000.png`` in ``movie``.
3. Choose **Particles → Track All Cells**, and select all six images.  This
   takes from ten seconds to a minute.

.. figure:: tutorials/ecolitool_tracks.png
   :alt: The window of ecolitool with a hologram of many cells, and short
         numbered paths on five of them.
   :width: 100%

   The program follows five cells through the six images.  The paths are
   short, because the cells swim only a few micrometers in that time.  The
   faint patterns are from cells that are too far from the focal plane to be
   measured.

The spherical aberration is measured from the cells, unless its box is checked,
and the result is entered in the panel.  The work is shared among the
processors of the computer, and the status bar shows how much is done.  Esc
stops, and keeps nothing.  For very long sequences, or to change the settings
of the analyzer, call it from a script instead: see :doc:`celltracker`.

Following one cell
------------------

**Particles → Track Cell** (Ctrl+Shift+T) follows a cell through a sequence of
images, for example of a cell that swims.  Estimate the cell in one of the
images first, check the fit, and then choose the images of the sequence,
the one that is shown among them.  They are taken in the order of the numbers
in their names and divided by the background of the window.

The shape of the cell and the optics are held fixed, and the position and
orientation are fitted in each image, forward from the one that is shown and
then backward from it.  The region has the size of the one on the image, and
moves with the cell.  In each image the cell is looked for within 3.5 μm of
the place where its last step leads, by bringing the light to a focus near its
last height.  An image takes about half a second.  The track ends when
the cell leaves the image.  Esc stops, and keeps the images that are done.

The path is drawn on the image, and **Particles → Save Track** writes it as
HDF5, JSON or CSV, one row for each image: the pose, the reduced chi-squared
(``redchi``) and the evidence for the sign of the tilt (``dchi2``).  The sign
of ``theta`` is not determined in an image where ``dchi2`` is below 60, and may
then change from one image to the next.  An image with a large ``redchi`` may
be one where the track has moved to another cell.

One image does not fix the shape of a cell well: a longer and thinner cell with
another tilt makes nearly the same hologram.  **Particles → Refine Shape** fits
one shape to as many as six images of the track, those in which the
orientations of the cell differ most, and tracks the cell again with it.  It
shows the old shape and the new one, and asks which to use.  A parameter that
is fixed keeps its value.  It helps least for a cell that hardly turns, and it
cannot correct an error that all of the images share, such as that of a wrong
spherical aberration.

Track All Cells does this for every cell, so Refine Shape is only for the track
of a single cell.  A single image needs none of this: Estimate, Optimize and
Save Result work without a track.

Limits
------

The model computes the T-matrix of the cell in double precision, which is
accurate for a cell up to about 4 μm long overall (for a radius of 0.5 μm at
the default optics), and refuses a longer one: the status bar says so while
the parameters are changed.  The model of the cell is a spherocylinder; a
cell of another shape fits with a systematic error that grows with the
difference.

The refractive index of a cell is not a constant of the species.  That of
*E. coli* K12 rises toward short wavelengths, about 1.395 at 660 nm and 1.405
at 447 nm (Balaev *et al.*, 2003, in the references), and Wang, Garmann and
Manoharan found 1.36 to 1.39 at 660 nm for different cells.  Compare fitted
values of ``n_p`` only at one wavelength.

References
----------

The model and the fits of ecolitool follow the holographic analysis of
colloidal spheres (Lee *et al.*, 2007; Martin *et al.*, 2022) with the
scattering model of a rod-like cell that Wang, Garmann and Manoharan used for
*E. coli*: they fitted the scattered field of a spherocylinder, from the
discrete dipole approximation, to each hologram with the Levenberg-Marquardt
algorithm, starting each frame from the fit of the previous one.  ecolitool
computes the field from the T-matrix of the cell instead.  The start from
a reconstruction follows Dixon, Cheong and Grier (2011).  The fit in the
approximation of weak scattering, the test of the sign of the tilt, and the
shape held fixed along a trajectory are developed for this package: we know of
no published description of them.

Wang, Garmann and Manoharan measure the polar angle of the cell from the
optical axis and its azimuth from the laboratory y axis, and follow it in the
direction of its travel.  ecolitool measures ``theta`` from the imaging plane
(``pi/2`` minus their angle) and ``phi`` from the x axis, and its
orientation is an axis, without a sense.

These papers, and others on the holography of bacteria, are listed in
:doc:`references`.
