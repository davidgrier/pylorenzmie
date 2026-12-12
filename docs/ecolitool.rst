ecolitool
=========

**ecolitool** is the program of :doc:`lmtool` for holograms of rod-like cells
such as *E. coli*.  It fits the hologram of a spherocylinder, a cylinder with
a hemispherical cap at each end, with the position, the shape (radius,
length and refractive index) and the orientation of the cell as the
parameters, and tells how well the data determine the sign of its tilt.

.. image:: tutorials/ecolitool_image.png
   :alt: ecolitool with a synthetic hologram of a cell and its outline
   :width: 100%

Launching
---------

The program needs a Qt binding and Numba:
``pip install pylorenzmie[pyqt6,numba]``.  Then::

    ecolitool [image.png] [--background background.png] [--dark 22]

or ``python -m pylorenzmie.ecolitool``.  The options, the normalization and
the dark count are those of :doc:`lmtool`; without a file, the program asks
for one.

The panel is that of lmtool with the shape of the cell, ``a_p`` (radius),
``l_p`` (straight length of the cylinder, so that the length overall is
``l_p + 2 a_p``) and ``n_p``, and its orientation: ``theta``, the inclination
of its axis from the imaging plane (0: in the plane; pi/2: along the optical
axis), and ``phi``, the azimuth of the axis from the polarization of the
light, both in radians.  The yellow outline on the image is the shadow of the
cell where the model has it.

Getting started
---------------

1. Install with ``pip install pylorenzmie[pyqt6,numba]`` and start
   ``ecolitool image.png --background background.png`` (give ``--dark`` if the
   camera has a black level, and ``--saturation`` for the largest value that
   the camera records).  Without a background image the median of the image
   is used, which is only as good as the image is empty.
2. Set the **wavelength**, the **magnification** (μm per pixel) and the
   index of the **medium** in the Instrument box to match the experiment.
3. Press **Find Particles**, choose the candidate that is on a cell with
   **Particles → Next Particle**, or put the region on the cell by hand.
4. Press **Estimate**, and read the status bar: it warns when the fit is poor
   (reduced chi-squared above 2), when ``z_p`` is not positive, or when the
   sign of the tilt is not determined.  Then **Optimize**.
5. **File → Save Results** writes the fit of each checked cell, one row
   each: its position, shape and orientation, with the reduced
   chi-squared.

ecolitool is a preview.  It has been tested on synthetic holograms only; if
a fit of a real hologram looks wrong, keep the image and the parameters, and
tell the maintainer.  The model assumes a cell that is a spherocylinder with
a uniform index, and a long cell (more than about 4 μm overall at a
wavelength of 0.45 μm) is outside what it computes.

Examples
--------

The images in ``docs/tutorials`` are synthetic holograms of three cells, 161 pixels square with several rings each,
made by ``tools/make_ecoli_examples.py`` with the model of the program at its
default optics (wavelength 0.447 μm, 0.048 μm per pixel, index of the medium
1.34) and noise of 0.02, in 8 bits with a background of 128 gray levels::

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

Find Particles proposes the candidates of the circle transform, which is made
for round patterns: for a cell its positions are off by several pixels, and it
may propose one that is not a cell.  Choose the candidate on the cell with
**Particles → Next Particle** (or move the region of interest by hand) and
press **Estimate**.

Estimate
--------

Estimate fits the cell in stages: the sphere that fits best, a search over
the orientation and the length on a subsample of the pixels, and then the
position and orientation, the length, and the radius and index, each freed in
turn.  It takes 20 to 140 s for
these images (more pixels take longer), runs in the background and stops at
Esc.  When it
is done, the status bar gives the reduced chi-squared of the fit and the
evidence for the sign of the tilt, and the parameters of the cell are in the
panel.  For the three examples it finds the cell to a part in a hundred or
better, and **Optimize** refines it with the robust fit of lmtool.

.. image:: tutorials/ecolitool_fit.png
   :alt: the data, the model and the residuals after an estimate
   :width: 100%

The sign of the tilt
^^^^^^^^^^^^^^^^^^^^

A cell tilted toward the camera and one tilted away by the same angle make
nearly the same hologram, so the data may not say which way the cell leans.
Estimate fits the opposite tilt as well, with the shape held fixed, and
reports the difference of the chi-squared values as ``Δχ²``.  A value of 20
or more means that the sign is determined, as for ``ecoli_oblique.png``
(140,000) and ``ecoli_endon.png`` (640,000); a value near zero means that it
is not, as for ``ecoli_inplane.png`` (3), and the program says so.
The sign cannot be determined for a cell in the imaging plane, whatever the
noise, and it is determined less well the farther the cell is from the
camera.

.. image:: tutorials/ecolitool_inplane.png
   :alt: the in-plane example, where the sign of the tilt is not determined
   :width: 100%

**Particles → Flip Tilt** (Ctrl+T) swaps the orientation for the one with
the opposite tilt, the fit of the mirror state that Estimate made, and swaps
back when pressed again.  A tracking of a cell through a sequence of frames
can use the continuity of its motion to choose.

Limits
------

The model computes the T-matrix of the cell in double precision, which is
accurate for a cell up to about 4 μm long overall (for a radius of 0.5 μm at
the default optics), and refuses a longer one: the status bar says so while
the parameters are changed.  The model of the cell is a spherocylinder; a
cell of another shape fits with a systematic error that grows with the
difference.
