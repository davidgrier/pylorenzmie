'''Global parameter estimator using the azimuthal radial profile.'''

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pylorenzmie.lib import Azimuthal
from pylorenzmie.lib.lmtypes import Bounds, Properties
from pylorenzmie.analysis.BaseEstimator import BaseEstimator
from pylorenzmie.analysis.DEEstimator import _DESearch
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.theory import LorenzMie


@dataclass(eq=False)
class RadialEstimator(_DESearch, BaseEstimator):
    '''Estimate particle parameters by global search on the azimuthal profile.

    Computes the azimuthal average of the hologram once, then uses
    differential evolution (DE) to find the parameter set that minimizes
    the residual between a 1-D radial model evaluation and that profile.

    Because a sphere's hologram is rotationally symmetric, the full 2-D pixel
    comparison in :class:`~pylorenzmie.analysis.DEEstimator.DEEstimator` can be
    reduced to a 1-D radial comparison with no loss of information about *z_p*,
    *a_p*, or *n_p*.  This makes each DE objective evaluation roughly an order
    of magnitude cheaper than
    :class:`~pylorenzmie.analysis.DEEstimator.DEEstimator` while retaining the
    robustness of global search and adding *n_p* estimation that
    :class:`~pylorenzmie.analysis.Estimator.Estimator` cannot provide.

    Inherits from :class:`~pylorenzmie.analysis.BaseEstimator.BaseEstimator`.

    Parameters
    ----------
    model : LorenzMie
        Generative scattering model shared with
        :class:`~pylorenzmie.analysis.Optimizer.Optimizer`. The particle
        parameters on this model are updated in-place.
    bounds : dict, optional
        Mapping of parameter name to ``(min, max)`` search range, in the
        units of the parameter: ``z_p`` in pixels, ``a_p`` in μm.
        Default: ``None``, which searches ``z_p`` from 1 to 200 μm (at the
        magnification of the instrument, see
        :func:`~pylorenzmie.analysis.DEEstimator.default_bounds`),
        ``a_p`` from 0.25 to 5 μm and ``n_p`` from 1.3 to 2.7.
    popsize : int, optional
        DE population size multiplier (population = popsize ×
        len(bounds)).  Default: 10.
    seed : int or None, optional
        Random seed for :func:`scipy.optimize.differential_evolution`.
        Default: ``None``.

    Notes
    -----
    ``x_p`` and ``y_p`` are set by
    :meth:`~pylorenzmie.analysis.BaseEstimator.BaseEstimator.find_center`
    before the search begins; only the parameters listed in ``bounds`` are
    varied.

    The model coordinates are temporarily replaced by a 1-D radial spoke
    from ``(x_p, y_p)`` along the polarization of the illumination (the x
    axis by default), at ``r = 0, 1, …, n_radii - 1``, and restored on exit,
    even if an exception occurs.

    This estimator assumes the hologram is rotationally symmetric about the
    particle position, which holds for spherical particles.  For non-spherical
    scatterers use :class:`~pylorenzmie.analysis.DEEstimator.DEEstimator`
    instead.

    The default ``settings['workers'] = 1`` is appropriate here because each
    objective evaluation is inexpensive (~100 model points vs ~1000–2000 for
    :class:`~pylorenzmie.analysis.DEEstimator.DEEstimator`).  Set
    ``workers=-1`` to distribute over all cores if you are running very large
    population sizes or tight tolerances.

    Use :class:`~pylorenzmie.analysis.Estimator.Estimator` for a fast
    conventional estimate when the fringe pattern is clean and *n_p* is known.
    Use this class when you need a robust estimate of *n_p* as well as *z_p*
    and *a_p*.  Use :class:`~pylorenzmie.analysis.DEEstimator.DEEstimator` for
    non-spherical particles or when rotational symmetry cannot be assumed. '''

    model: LorenzMie
    bounds: Bounds | None = None
    popsize: int = 10
    seed: int | None = None
    settings: dict = field(default_factory=lambda: {'tol': 0.01,
                                                     'polish': False,
                                                     'updating': 'deferred',
                                                     'workers': 1})

    @BaseEstimator.properties.getter
    def properties(self) -> Properties:
        '''RadialEstimator configuration.'''
        return dict(popsize=self.popsize,
                    bounds=self.bounds,
                    settings=self.settings)

    def estimate(self, hologram: Hologram) -> pd.Series:
        '''Estimate particle parameters from the azimuthal radial profile.

        Parameters
        ----------
        hologram : Hologram
            Normalized hologram crop to analyze.

        Returns
        -------
        result : pandas.Series
            Estimated particle properties (same keys as
            :attr:`~pylorenzmie.theory.Particle.Particle.properties`).
        '''
        x_p, y_p = self.find_center(hologram)
        particle = self.model.single()
        particle.x_p = x_p
        particle.y_p = y_p

        cx, cy = hologram.corner
        profile = Azimuthal.avg(hologram.data,
                                center=(x_p - cx, y_p - cy))
        n_radii = len(profile)
        radii = np.arange(n_radii, dtype=float)
        angle = self.model.instrument.polarization
        coords = np.vstack([x_p + radii * np.cos(angle),
                            y_p + radii * np.sin(angle)])
        self._search(profile, coords, self._bounds())
        return pd.Series(self.model.single().properties)

    @classmethod
    def example(cls) -> None:  # pragma: no cover
        '''Run a demonstration of the class, for use as a script.'''
        from time import perf_counter
        from pylorenzmie.utilities import example_hologram

        model = LorenzMie()
        model.instrument.wavelength = 0.447
        model.instrument.magnification = 0.048
        model.instrument.n_m = 1.34

        estimator = cls(model=model, seed=0)

        print(f'{cls.__name__} example')
        start = perf_counter()
        result = estimator.estimate(example_hologram())
        print(f'Time: {perf_counter() - start:.3f} s')
        print(result)


if __name__ == '__main__':  # pragma: no cover
    RadialEstimator.example()
