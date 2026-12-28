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
axis), and ``phi``, the azimuth of the axis from the x axis of the image, both
in radians.  The **polarization** control is the direction of the light from
the same axis: 0, or 1.571 if the camera is rotated by 90 degrees.  The
**spherical** control is the spherical aberration of the microscope, in
wavelengths, with the sign and the scale of
:func:`~pylorenzmie.theory.Aberrated.Aberrated`.  The yellow outline on the image is the shadow of the
cell where the model has it.

Getting started
---------------

1. Install with ``pip install pylorenzmie[pyqt6,numba]`` and start
   ``ecolitool image.png --background background.png`` (give ``--dark`` if the
   camera has a black level, and ``--saturation`` for the largest value that
   the camera records).  Without a background image the median of the image
   is used, which is only as good as the image is empty.  ``ecolitool`` alone
   opens an example, a recorded hologram of swimming *E. coli* in water, with
   its wavelength, magnification and background.  Its sharp cells are below
   the focal plane.  Estimate takes a few seconds on one.
2. Set the **wavelength**, the **magnification** (μm per pixel) and the
   index of the **medium** in the Instrument box to match the experiment.
3. Press **Find Particles**, choose the candidate that is on a cell with
   **Particles → Next Particle**, or put the region on the cell by hand.  The
   region of a candidate reaches as far as its fringes stand out from the
   background.  The magnification must be right: cells are looked for by
   their size.
4. Press **Estimate**, and read the status bar: it warns when the fit is poor
   (reduced chi-squared above 2), or when the sign of the tilt is not
   determined.  Then **Optimize**.  ``z_p`` is negative for a cell below the
   focal plane, on the side away from the light source: its hologram has a
   dark center where that of a cell above the plane has a bright one.  Estimate
   first measures the **noise** in the region, unless you have set it.
5. Estimate several cells.  Estimate also finds the **spherical** aberration,
   which belongs to the microscope: when three cells agree on it, the
   program offers to fix it, which makes the other estimates faster and
   surer.  If you know it, set it and check its box.  With a wrong value a
   fit can look good though the size and the height of the cell are wrong.  The region must reach far
   enough, about 60 pixels at 0.17 μm per pixel for a cell at 150 pixels:
   the aberration acts on the steepest rays, which make the outer rings.
6. **File → Save Results** writes the fit of each checked cell, one row
   each: its position, shape and orientation, with the reduced
   chi-squared.

ecolitool is a preview.  It has been tested on synthetic holograms and on a few
recorded ones of cells whose size was not measured in another way; if a fit
of a real hologram looks wrong, keep the image and the parameters, and tell the
maintainer.  The model assumes a cell that is a spherocylinder with
a uniform index, and a long cell (more than about 4 μm overall at a
wavelength of 0.45 μm) is outside what it computes.

Examples
--------

The images in ``docs/tutorials`` are synthetic holograms of three cells,
161 pixels square with several rings each, made by ``tools/make_ecoli_examples.py`` with the model of the program at its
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

Find Particles lists the places about which the image is most symmetric when
it is turned by 180 degrees, as the hologram of a cell nearly is, the
strongest first.  It may propose one that is not a cell.  Choose the candidate on the cell with
**Particles → Next Particle** (or move the region of interest by hand) and
press **Estimate**.

Estimate
--------

Estimate brings the light of the hologram to a focus by Rayleigh-Sommerfeld
propagation, which gives the height of the cell, its side of the focal plane
and its direction.  From there it fits the position, orientation, shape and
spherical aberration with a model for cells that scatter weakly, as bacteria
in water do.  Parameters of the shape and an aberration that are fixed keep
their values.  This takes a second or two.  If the full model then finds the
result poor, as it can for a cell that is steep and near the focal plane, it
fits the cell too, in a few seconds more.  Estimate runs in the background and
stops at Esc.  When it is done, the status bar gives the reduced chi-squared of the fit and the
evidence for the sign of the tilt, and the parameters of the cell are in the
panel.  For the three examples, whose spherical aberration is 0,
it finds the shape of the cell to 5% or better if the aberration is fixed at
0, and **Optimize** refines it with the robust fit of the full model.

.. image:: tutorials/ecolitool_fit.png
   :alt: the data, the model and the residuals after an estimate
   :width: 100%

The sign of the tilt
^^^^^^^^^^^^^^^^^^^^

A cell tilted toward the camera and one tilted away by the same angle make
nearly the same hologram, so the data may not say which way the cell leans.
Estimate fits the opposite tilt as well, and
reports the difference of the chi-squared values as ``Δχ²``.  A value of 60
or more means that the sign is determined, as for ``ecoli_oblique.png``
(40,000), ``ecoli_endon.png`` (5,000) and even ``ecoli_inplane.png``
(600), which is tilted by 0.04 radians.  A smaller value means that it is
not, and the program says so.  The evidence vanishes for a cell in the imaging
plane, whatever the noise, and is weaker for one that is farther from the
focal plane or in a noisier image: a recorded cell can need a tilt of 0.1
radians or more.

**Particles → Flip Tilt** (Ctrl+T) swaps the orientation for the one with
the opposite tilt, the fit of the mirror state that Estimate made, and swaps
back when pressed again.

Following a cell
----------------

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

A single image needs none of this: Estimate, Optimize and Save Results work
without a track.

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
approximation of weak scattering, the test
of the sign of the tilt, and the shape held fixed along a trajectory are
developed for this package: we know of no published description of them.

Wang, Garmann and Manoharan measure the polar angle of the cell from the
optical axis and its azimuth from the laboratory y axis, and follow it in the
direction of its travel.  ecolitool measures ``theta`` from the imaging plane
(``pi/2`` minus their angle) and ``phi`` from the x axis, and its
orientation is an axis, without a sense.

Holography of swimming bacteria

1. A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking E. coli runs and
   tumbles with scattering solutions and digital holographic microscopy,"
   *Optics Express* **24**, 23719-23725 (2016).  Fits a scattering model of
   a spherocylinder to holograms of swimming *E. coli*; the refractive
   index of the cells is 1.36 to 1.39.
2. F. C. Cheong, C. C. Wong, Y. Gao, M. H. Nai, Y. Cui, S. Park, L. J.
   Kenney and C. T. Lim, "Rapid, high-throughput tracking of bacterial
   motility in 3D via phase-contrast holographic video microscopy,"
   *Biophysical Journal* **108**, 1248-1256 (2015).
3. S. A. Matthews *et al.*, "Real-time 3D tracking of swimming microbes
   using digital holographic microscopy and deep learning," *PLoS ONE*
   **19**, e0301182 (2024).  A neural network detects the microbes, which
   makes tracking fast.
4. C.-W. Tai, A. Ahmadzadegan, A. Ardekani and V. Narsimhan, "A forward
   reconstruction, holographic method to overcome the lens effect during 3D
   detection of semi-transparent, non-spherical particles," *Soft Matter*
   **19**, 115-127 (2023).  Reconstruction without a scattering model;
   it follows the 3D motion of *E. coli* in holographic video.
5. P. Liu, L. Chin, W. Ser, T. Ayi, P. Yap, T. Bourouina and Y. Leprince-Wang,
   "Real-time measurement of single bacterium's refractive index using
   optofluidic immersion refractometry," *Procedia Engineering* **87**,
   356-359 (2014).
6. A. Wang, T. G. Dimiduk, J. Fung, S. Razavi, I. Kretzschmar, K. Chaudhary
   and V. N. Manoharan, "Using the discrete dipole approximation and
   holographic microscopy to measure rotational dynamics of non-spherical
   colloidal particles," *Journal of Quantitative Spectroscopy and Radiative
   Transfer* **146**, 499-509 (2014).  The discrete dipole approximation and
   holography for rods and Janus particles.
7. A. E. Balaev, K. N. Dvoretski and V. A. Doubrovski, "Determination of
   refractive index of rod-shaped bacteria from spectral extinction
   measurements," *Proceedings of SPIE* **5068**, 375-380 (2003).
   The refractive index of *E. coli* K12 from the T-matrix analysis of its
   extinction: 1.397 at 589 nm, and rising toward short wavelengths.
8. M. A. Yurkin and A. G. Hoekstra, "The discrete-dipole-approximation code
   ADDA: capabilities and known limitations," *Journal of Quantitative
   Spectroscopy and Radiative Transfer* **112**, 2234-2247 (2011).

Holographic analysis of colloids

9. S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang, A. van
   Blaaderen, P. van Oostrum and D. G. Grier, "Characterizing and tracking
   single colloidal particles with video holographic microscopy," *Optics
   Express* **15**, 18275-18282 (2007).
10. C. Martin, L. E. Altman, S. Rawat, A. Wang, D. G. Grier and V. N.
    Manoharan, "In-line holographic microscopy with model-based analysis,"
    *Nature Reviews Methods Primers* **2**, 83 (2022).

T-matrix method

11. P. C. Waterman, "Symmetry, unitarity, and geometry in electromagnetic
    scattering," *Physical Review D* **3**, 825-839 (1971).
12. M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix
    computations of light scattering by nonspherical particles: a review,"
    *Journal of Quantitative Spectroscopy and Radiative Transfer* **55**,
    535-575 (1996).
13. M. I. Mishchenko and L. D. Travis, "Capabilities and limitations of a
    current FORTRAN implementation of the T-matrix method for randomly
    oriented, rotationally symmetric scatterers," *Journal of Quantitative
    Spectroscopy and Radiative Transfer* **60**, 309-324 (1998).
