# Example images

The holograms that ship with the package.

* `crop.png`, `image0010.png` and `image0400.png`: colloidal spheres.
* `ecoli.png`: a normalized hologram of swimming *E. coli* (recorded, not
  synthetic, on 2026-12-27; the first frame of a sequence), 1280 x 1024
  pixels, 8 bits.  `ecolitool` opens it when it is started without a file,
  with the settings in `ecoli.json`:
  * Vacuum wavelength: 0.640 μm
  * Magnification: 0.173 μm/pixel
  * Medium: water, index 1.3315
  * Background: 100 (measured: the median of the image)

  The settings hold only what a user knows about the microscope, and nothing
  that a fit found, so that the example is as hard as any other image.  Fits
  put the sharp cells 125 to 190 pixels below the focal plane, with a
  spherical aberration of about 2.

  Not known: the position of the focal plane in the sample, the polarization,
  and the true size and pose of the cells.  The bright marks beside the cells
  are probably left by the subtraction of the background.  To use another
  frame, replace the two files and this description.

  The whole sequence, six frames, is `docs/tutorials/ecoli_movie.zip`, the
  practice movie of the guides.  It is not part of the package.
