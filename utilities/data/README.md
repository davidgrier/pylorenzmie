# Example images

The holograms that ship with the package.

* `crop.png`, `image0010.png` and `image0400.png`: colloidal spheres.
* `ecoli.png`: a normalized hologram of swimming *E. coli* (recorded, not
  synthetic, on 2026-12-27; the first frame of a sequence), 1280 x 1024
  pixels, 8 bits.  `ecolitool` opens it when it is started without a file,
  with the settings in `ecoli.json`:
  * Vacuum wavelength: 0.640 um
  * Magnification: 0.173 um/pixel
  * Medium: water, index 1.3315
  * Background: 100 (measured: the median of the image)
  * Spherical aberration: 2.0 (measured: fits of eight cells in two frames
    that vary it give 1.2 to 2.5, six of them 1.9 to 2.5)
  * Height to start from: -140 pixels.  The sharp cells are below the focal
    plane, at 125 to 190 pixels according to the fits.

  Not known: the position of the focal plane in the sample, the polarization,
  and the true size and pose of the cells.  The bright marks beside the cells
  are probably left by the subtraction of the background.  To use another
  frame, replace the two files and this description.
