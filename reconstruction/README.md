# reconstruction

The light field above and below the focal plane, computed from a hologram
with the Rayleigh-Sommerfeld propagator, without a model of the particle:
`RayleighSommerfeld` refocuses a region, deconvolves the volume, and finds the
height and the direction of an elongated particle.  It depends on `theory`
only for the `Instrument`, and on nothing in `analysis`.
