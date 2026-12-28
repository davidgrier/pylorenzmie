# reconstruction

The light in a volume, computed from a hologram with the Rayleigh-Sommerfeld
propagator, without a model of what scattered it.  `RayleighSommerfeld`
refocuses a hologram at any height, deconvolves the volume to show the objects
in it, and finds the height and the direction of a small one.  It is for any
sample: aggregates, several objects at different heights, cells, colloidal
particles.  The guide is `docs/reconstruction.rst`.

![A recorded hologram of a cell of E. coli, the image refocused at the height of
the cell, and the deconvolved volume from above and from the
side](../docs/images/reconstruction_cell.png)

The method is that of S.-H. Lee and D. G. Grier, [*Optics Express* **15**, 1505
(2007)](https://doi.org/10.1364/OE.15.001505), and the deconvolution that of
L. Dixon, F. C. Cheong and D. G. Grier, [*Optics Express* **19**, 16410
(2011)](https://doi.org/10.1364/OE.19.016410).  The guide has the other
references.

It depends on `theory` only for the `Instrument`, and on nothing in
`analysis`, which uses it to start fits.
