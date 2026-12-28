# reconstruction

The light in a volume, computed from a hologram with the Rayleigh-Sommerfeld
propagator, without a model of what scattered it.  `RayleighSommerfeld`
refocuses a hologram at any height, deconvolves the volume to show the objects
in it, and finds the height and the direction of a small one.  It is for any
sample: aggregates, several objects at different heights, cells, colloidal
particles.  The guide is `docs/reconstruction.rst`.

It depends on `theory` only for the `Instrument`, and on nothing in
`analysis`, which uses it to start fits.
