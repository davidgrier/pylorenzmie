'''Every calculator computes a hologram from the field that it has.'''

import importlib.util
import unittest

import numpy as np

from pylorenzmie.theory import Sphere
from pylorenzmie.theory.Aberrated import Aberrated
from pylorenzmie.theory.Distorted import Distorted
from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Sphere import ModelDomainError


def _calculators():
    found = [LorenzMie]
    if importlib.util.find_spec('numba'):
        from pylorenzmie.theory.numbaLorenzMie import numbaLorenzMie
        found.append(numbaLorenzMie)
    if importlib.util.find_spec('jax'):
        from pylorenzmie.theory.jaxLorenzMie import jaxLorenzMie
        found.append(jaxLorenzMie)
    if importlib.util.find_spec('torch'):
        import torch
        if torch.backends.mps.is_available() or torch.cuda.is_available():
            from pylorenzmie.theory.torchLorenzMie import torchLorenzMie
            found.append(torchLorenzMie)
    if importlib.util.find_spec('cupy'):
        from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie
        found.append(cupyLorenzMie)
    return found


CALCULATORS = _calculators()


def hologram(cls, **kwargs):
    model = cls(coordinates=LorenzMie.meshgrid((21, 24)), **kwargs)
    model.particle = Sphere(a_p=0.75, n_p=1.5, x_p=9., y_p=12., z_p=80.)
    return model.hologram()


class TestAnOverriddenStep(unittest.TestCase):

    def check(self, change, **kwargs):
        '''A change that removes the field leaves the incident wave.'''
        for base in CALCULATORS:
            with self.subTest(base.__name__):
                np.testing.assert_allclose(hologram(change(base), **kwargs),
                                           1.,
                                           atol=1e-6)

    def test_field(self):
        def change(base):
            class Changed(base):
                def field(self, **kwargs):
                    return 0. * super().field(**kwargs)
            return Changed
        self.check(change)

    def test_scattered_field(self):
        def change(base):
            class Changed(base):
                def scattered_field(self, particle, **kwargs):
                    return 0. * super().scattered_field(particle, **kwargs)
            return Changed
        self.check(change)
        self.check(lambda base: Aberrated(change(base)), spherical=1.)
        self.check(lambda base: change(Aberrated(base)), spherical=1.)

    def test_aberration(self):
        def change(base):
            class Changed(Aberrated(base)):
                def _aberration(self, r_p):
                    return 0. * super()._aberration(r_p)
            return Changed
        self.check(change, spherical=1., piston=0.2)

    def test_displacements(self):
        def change(base):
            return type('Changed', (base,), {'_displacements': _moved})

        expected = hologram(change(LorenzMie))
        self.assertGreater(np.abs(expected - hologram(LorenzMie)).max(), 0.01)
        for base in CALCULATORS:
            if not base.warpable:
                continue
            with self.subTest(base.__name__):
                np.testing.assert_allclose(hologram(change(base)),
                                           expected,
                                           atol=1e-10)

    def test_no_jacobian_of_a_changed_field(self):
        for base in CALCULATORS:
            if not base().jac_params:
                continue

            class Changed(base):
                def field(self, **kwargs):
                    return super().field(**kwargs)

            self.assertEqual(Changed().jac_params, frozenset())
            self.assertTrue(Aberrated(base)().jac_params)


def _moved(self, particle):
    return LorenzMie._displacements(self, particle) + [[3.], [0.], [0.]]


class TestDomain(unittest.TestCase):

    def test_a_radius_is_positive(self):
        for a_p in (-0.75, 0., np.nan):
            with self.subTest(a_p=a_p), self.assertRaises(ModelDomainError):
                Sphere(a_p=a_p).ab(1.34, 0.447)

    @unittest.skipUnless(importlib.util.find_spec('numba'), 'needs Numba')
    def test_a_cell_cannot_be_distorted(self):
        from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
        with self.assertRaises(TypeError):
            Distorted(TMatrixLorenzMie)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
