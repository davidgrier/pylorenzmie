'''The direction of the polarization of the illumination.'''

import importlib.util
import unittest

import numpy as np

from pylorenzmie.analysis import (Estimator, Feature, Hologram, Optimizer,
                                  RadialEstimator)
from pylorenzmie.theory import Instrument, Sphere
from pylorenzmie.theory.Aberrated import Aberrated
from pylorenzmie.theory.Distorted import Distorted
from pylorenzmie.theory.LorenzMie import LorenzMie

ANGLE = 0.7
CENTER = (20., 24.)


def _calculators():
    '''The calculators that work here, with the error of their holograms.'''
    found = [(LorenzMie, 1e-12)]
    if importlib.util.find_spec('numba'):
        from pylorenzmie.theory.numbaLorenzMie import numbaLorenzMie
        found.append((numbaLorenzMie, 1e-12))
    if importlib.util.find_spec('jax'):
        from pylorenzmie.theory.jaxLorenzMie import jaxLorenzMie
        found.append((jaxLorenzMie, 1e-10))
    if importlib.util.find_spec('torch'):
        import torch
        if torch.backends.mps.is_available():
            from pylorenzmie.theory.torchLorenzMie import torchLorenzMie
            found.append((torchLorenzMie, 1e-4))
    return found


CALCULATORS = _calculators()


def rotated(points, angle=ANGLE):
    '''Points (or vectors) turned about the origin of the image plane.'''
    c, s = np.cos(angle), np.sin(angle)
    x, y, *rest = points
    return np.array([c * x - s * y, s * x + c * y, *rest])


def spheres():
    return [Sphere(a_p=0.75, n_p=1.59, x_p=20., y_p=24., z_p=100.),
            Sphere(a_p=0.4, n_p=1.45, x_p=5., y_p=30., z_p=140.)]


def turn(particle, angle=ANGLE):
    particle.x_p, particle.y_p = rotated((particle.x_p, particle.y_p), angle)
    return particle


class TestPolarization(unittest.TestCase):

    def pair(self, cls, particles, **kwargs):
        '''A model, and the same one with everything turned by ANGLE.'''
        coordinates = LorenzMie.meshgrid((41, 48))
        turned = rotated(coordinates)
        center = kwargs.pop('center', None)
        first, second = dict(kwargs), dict(kwargs)
        if center is not None:
            first['x_c'], first['y_c'] = center
            second['x_c'], second['y_c'] = rotated(center)
        a = cls(coordinates=coordinates, **first)
        b = cls(coordinates=turned,
                instrument=Instrument(polarization=ANGLE),
                **second)
        a.particle = particles()
        b.particle = ([turn(p) for p in particles()]
                      if isinstance(a.particle, list) else turn(particles()))
        return a, b

    def test_the_default_is_along_x(self):
        self.assertEqual(Instrument().polarization, 0.)
        self.assertEqual(Instrument().properties['polarization'], 0.)

    def test_turning_everything_changes_nothing(self):
        for cls, atol in CALCULATORS:
            for name, particles in (('sphere', lambda: spheres()[0]),
                                    ('cluster', spheres)):
                for bohren in (True, False):
                    with self.subTest(cls.__name__, of=name, bohren=bohren):
                        a, b = self.pair(cls, particles)
                        np.testing.assert_allclose(a.hologram(bohren=bohren),
                                                   b.hologram(bohren=bohren),
                                                   rtol=0,
                                                   atol=atol)

    def test_the_field_turns_with_the_polarization(self):
        for cls, atol in CALCULATORS:
            with self.subTest(cls.__name__):
                a, b = self.pair(cls, lambda: spheres()[0])
                fields = [np.asarray(m.field().cpu())
                          if hasattr(m.field(), 'cpu') else m.field()
                          for m in (a, b)]
                np.testing.assert_allclose(rotated(fields[0]),
                                           fields[1],
                                           rtol=0,
                                           atol=atol)

    def test_calculators_agree_with_numpy(self):
        # with a pixel on the axis, where the azimuth is not defined
        for cls, atol in CALCULATORS[1:]:
            with self.subTest(cls.__name__):
                holograms = []
                for calculator in (LorenzMie, cls):
                    model = calculator(
                        coordinates=LorenzMie.meshgrid((41, 48)),
                        instrument=Instrument(polarization=ANGLE))
                    model.particle = spheres()[0]
                    holograms.append(model.hologram())
                np.testing.assert_allclose(*holograms, rtol=0, atol=atol)

    def test_a_polarization_along_y_swaps_the_axes(self):
        for cls, atol in CALCULATORS:
            with self.subTest(cls.__name__):
                model = cls(coordinates=LorenzMie.meshgrid((41, 41)))
                model.particle = Sphere(a_p=0.75,
                                        n_p=1.59,
                                        x_p=20.,
                                        y_p=20.,
                                        z_p=60.)
                along_x = model.hologram().reshape(41, 41)
                model.instrument.polarization = np.pi / 2.
                along_y = model.hologram().reshape(41, 41)
                np.testing.assert_allclose(along_y,
                                           along_x.T,
                                           rtol=0,
                                           atol=atol)
                self.assertGreater(np.abs(along_y - along_x).max(), 0.01)

    def test_opposite_directions_are_the_same(self):
        for cls, atol in CALCULATORS:
            with self.subTest(cls.__name__):
                model = cls(coordinates=LorenzMie.meshgrid((41, 48)),
                            instrument=Instrument(polarization=ANGLE))
                model.particle = spheres()[0]
                expected = model.hologram()
                model.instrument.polarization = ANGLE - np.pi
                np.testing.assert_allclose(model.hologram(),
                                           expected,
                                           rtol=0,
                                           atol=atol)

    def test_aberrations(self):
        aberrations = dict(spherical=2.,
                           coma=0.2,
                           astigmatism=0.3,
                           distortion=0.05,
                           piston=0.1,
                           center=(3., 9.))
        for cls, atol in CALCULATORS:
            with self.subTest(cls.__name__):
                a, b = self.pair(Aberrated(cls),
                                 lambda: spheres()[0],
                                 **aberrations)
                np.testing.assert_allclose(a.hologram(),
                                           b.hologram(),
                                           rtol=0,
                                           atol=5. * atol)

    def test_a_distorted_model(self):
        a, b = self.pair(Distorted(LorenzMie),
                         lambda: spheres()[0],
                         spherical=2.,
                         coma=0.2,
                         center=(3., 9.))
        np.testing.assert_allclose(a.hologram(),
                                   b.hologram(),
                                   rtol=0,
                                   atol=1e-9)

    @unittest.skipUnless(importlib.util.find_spec('numba'), 'needs Numba')
    def test_a_cell(self):
        from pylorenzmie.theory.Spherocylinder import Spherocylinder
        from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie

        def cell(phi=0.4):
            return Spherocylinder(a_p=0.4,
                                  l_p=1.,
                                  x_p=20.,
                                  y_p=24.,
                                  z_p=100.,
                                  theta=0.3,
                                  phi=phi)

        a, b = self.pair(TMatrixLorenzMie, cell)
        b.particle.phi += ANGLE         # phi is measured from the x axis
        np.testing.assert_allclose(a.hologram(),
                                   b.hologram(),
                                   rtol=0,
                                   atol=1e-10)
        # the scattering of the last orientation is not used again
        before = b.hologram()
        b.instrument.polarization = 0.
        self.assertGreater(np.abs(b.hologram() - before).max(), 1e-3)

    def test_a_calculator_without_it_refuses(self):
        model = LorenzMie()
        model._require_x_polarization()
        model.instrument.polarization = ANGLE
        with self.assertRaisesRegex(NotImplementedError, 'along x'):
            model._require_x_polarization()

    @unittest.skipUnless(importlib.util.find_spec('jax'), 'needs JAX')
    def test_the_jacobian_of_jax(self):
        from pylorenzmie.theory.jaxLorenzMie import jaxLorenzMie
        model = jaxLorenzMie(coordinates=LorenzMie.meshgrid((21, 24)),
                             instrument=Instrument(polarization=ANGLE))
        model.particle = Sphere(a_p=0.75, n_p=1.59, x_p=9.3, y_p=11., z_p=90.)
        jacobian = model.jac()
        step = 1e-4
        for name in ('x_p', 'z_p'):
            value = getattr(model.particle, name)
            sides = []
            for side in (step, -step):
                setattr(model.particle, name, value + side)
                sides.append(model.hologram())
            setattr(model.particle, name, value)
            np.testing.assert_allclose(jacobian[name],
                                       (sides[0] - sides[1]) / (2. * step),
                                       rtol=0,
                                       atol=1e-6)


class TestAnalysis(unittest.TestCase):

    def setUp(self):
        self.truth = dict(a_p=0.75, n_p=1.59, x_p=60.2, y_p=59.1, z_p=100.)
        self.instrument = Instrument(polarization=1.2, noise=0.02)
        model = LorenzMie(coordinates=LorenzMie.meshgrid((121, 121)),
                          instrument=self.instrument)
        model.particle = Sphere(**self.truth)
        noise = np.random.default_rng(0).normal(0., 0.02, 121 * 121)
        self.hologram = Hologram((model.hologram() + noise).reshape(121, 121))

    def test_a_fit_holds_it_fixed_and_can_free_it(self):
        model = LorenzMie(instrument=self.instrument)
        model.particle = Sphere(**self.truth)
        optimizer = Optimizer(model=model)
        self.assertIn('polarization', optimizer.fixed)
        result = optimizer.optimize(self.hologram)
        self.assertLess(result.redchi, 1.1)
        optimizer.variables = [*optimizer.variables, 'polarization']
        model.instrument.polarization = 0.9
        result = optimizer.optimize(self.hologram)
        self.assertAlmostEqual(result.polarization,
                               1.2,
                               delta=5. * result.dpolarization)
        self.assertLess(result.dpolarization, 0.1)

    def test_the_wrong_direction_shows_in_the_fit(self):
        model = LorenzMie(instrument=Instrument(noise=0.02))
        model.particle = Sphere(**self.truth)
        self.assertGreater(Optimizer(model=model)
                           .optimize(self.hologram).redchi, 1.3)

    def test_a_pair_holds_it_fixed(self):
        feature = Feature(self.hologram, centers=[(40., 60.), (80., 60.)])
        self.assertIn('polarization', feature.optimizer.fixed)

    def test_radial_estimators_do_not_depend_on_it(self):
        estimates = []
        for angle in (0., 1.2):
            instrument = Instrument(polarization=angle)
            model = LorenzMie(coordinates=LorenzMie.meshgrid((121, 121)),
                              instrument=instrument)
            model.particle = Sphere(**self.truth)
            simple = Estimator(instrument=instrument, n_p=1.59)
            radial = RadialEstimator(model=model, seed=0)
            for estimator in (simple, radial):
                estimator.center = (60.2, 59.1)
                estimator.max_shift = 0.
            estimates.append([simple.estimate(self.hologram),
                              radial.estimate(self.hologram)])
        for along_x, other in zip(*estimates, strict=True):
            for name in ('a_p', 'n_p', 'z_p'):
                self.assertAlmostEqual(along_x[name], other[name], places=6)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
