# Example images

The holograms that ship with the package.

* `crop.png`, `image0010.png` and `image0400.png`: colloidal spheres.
* `ecoli.png`: a typical normalized hologram of *E. coli* (recorded, not
  synthetic), 1280 x 1024 pixels, 8 bits.  `ecolitool` opens it when it is
  started without a file, with the settings in `ecoli.json`:
  * Vacuum wavelength: 0.640 um
  * Magnification: 0.173 um/pixel
  * Background: 100 (measured: the median of the image)
  * Index of the medium: 1.3315, that of water, which is assumed

  Not known: the polarization, and the true size and pose of the cells.  No
  fit of this image has been validated.  To use another frame, replace the
  two files and this description.
