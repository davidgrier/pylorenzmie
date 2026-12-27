import unittest
import sys

try:
    import cupy
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

import numpy as np
from pylorenzmie.theory.LorenzMie import LorenzMie as numpyLorenzMie
from pylorenzmie.lib import LMObject


@unittest.skipUnless(HAS_CUPY, 'cupy not available')
class TestCupyLorenzMie(unittest.TestCase):

    def setUp(self):
        from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie
        self.method = cupyLorenzMie()
        self.nmethod = numpyLorenzMie()

    def test_method(self):
        self.assertIn('cupy', self.method.method)
        self.assertEqual(self.nmethod.method, 'numpy')

    def test_single_precision_is_the_default(self):
        self.assertFalse(self.method.double_precision)
        self.assertEqual(self.method.dtype, cupy.float32)
        self.assertEqual(self.method.ctype, cupy.complex64)

    def test_single_precision_declares_the_steps_that_it_resolves(self):
        self.assertEqual(self.method.diff_steps['z_p'], 0.15)
        self.method.double_precision = True
        self.assertEqual(dict(self.method.diff_steps), {})
        self.method.double_precision = False
        self.assertEqual(self.method.diff_steps['a_p'], 1e-4)

    def test_only_a_polarization_along_x_is_supported(self):
        self.method.instrument.polarization = 0.5
        with self.assertRaises(NotImplementedError):
            self.method.field()

    def test_doubleprecision(self):
        self.method.double_precision = False
        self.assertFalse(self.method.double_precision)
        self.assertEqual(self.method.dtype, cupy.float32)
        self.method.double_precision = True
        self.assertTrue(self.method.double_precision)
        self.assertEqual(self.method.dtype, cupy.float64)
        self.assertEqual(self.method.ctype, cupy.complex128)

    def test_field_nocoordinates(self):
        self.method.coordinates = None
        field = self.method.field()
        self.assertIsNotNone(field)

    def test_field(self, bohren=False, cartesian=False):
        p = self.method.particle
        p.a_p = 1.
        p.n_p = 1.4
        p.r_p = [64, 64, 100]
        c = LMObject.meshgrid([128, 128])
        self.method.coordinates = c
        field = self.method.field(bohren=bohren, cartesian=cartesian)
        self.assertEqual(field.shape[1], c.shape[1])

    def test_field_bohren(self):
        self.test_field(bohren=True)

    def test_field_cartesian(self):
        self.test_field(cartesian=True)

    def test_field_both(self):
        self.test_field(bohren=True, cartesian=True)

    def test_compare_methods(self):
        '''CUDA and numpy pipelines must produce identical holograms.'''
        self.method.double_precision = True
        shape = [128, 128]
        c = LMObject.meshgrid(shape)
        self.method.coordinates = c
        self.nmethod.coordinates = c

        p = self.method.particle
        p.a_p = 1.
        p.n_p = 1.4
        p.r_p = [64, 64, 100]
        self.nmethod.particle = p

        holo = self.method.hologram().reshape(shape)
        nholo = self.nmethod.hologram().reshape(shape)
        self.assertTrue(np.allclose(holo, nholo, rtol=1e-5))

    def test_single_precision_is_accurate(self):
        '''Large spheres, whose angular functions need cos(theta) near 1,
        and small ones at large heights, whose phase is large.'''
        self.method.double_precision = False
        c = LMObject.meshgrid([201, 201])
        cases = ((0.5, 400., 2e-6),
                 (3., 200., 1e-3),
                 (5., 400., 1e-3))
        for a_p, z_p, atol in cases:
            with self.subTest(a_p=a_p, z_p=z_p):
                for model in (self.method, self.nmethod):
                    model.particle.r_p = [100., 100., z_p]
                    model.particle.a_p = a_p
                    model.coordinates = c
                np.testing.assert_allclose(self.method.hologram(),
                                           self.nmethod.hologram(),
                                           rtol=0.,
                                           atol=atol)

    def test_field_conventions_match_numpy(self):
        '''The field agrees with NumPy in every convention, in double and
        in single precision (the flags once reached the kernel in the
        wrong order, which only a test of a mixed pair of them can see).'''
        c = LMObject.meshgrid([64, 64])
        for z_p in (150., -150.):   # above and below the focal plane
            for model in (self.method, self.nmethod):
                model.particle.r_p = [30., 34., z_p]
                model.particle.a_p = 1.
                model.coordinates = c
            for double, atol in ((True, 1e-10), (False, 1e-4)):
                self.method.double_precision = double
                for kwargs in (dict(), dict(cartesian=False),
                               dict(bohren=False),
                               dict(cartesian=False, bohren=False)):
                    with self.subTest(z_p=z_p,
                                      double_precision=double,
                                      **kwargs):
                        np.testing.assert_allclose(
                            self.method.field(**kwargs),
                            self.nmethod.field(**kwargs),
                            rtol=0.,
                            atol=atol)

    def test_compare_methods_aberrated(self):
        '''Aberrated CUDA and numpy pipelines must agree.'''
        from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie
        from pylorenzmie.theory.Aberrated import Aberrated

        c = LMObject.meshgrid([128, 128])
        method = Aberrated(cupyLorenzMie)(coordinates=c)
        method.double_precision = True
        nmethod = Aberrated(numpyLorenzMie)(coordinates=c)

        p = method.particle
        p.a_p = 1.
        p.n_p = 1.4
        p.r_p = [64, 64, 100]
        nmethod.particle = p

        method.spherical = 0.9
        nmethod.spherical = 0.9
        holo = method.hologram()
        nholo = nmethod.hologram()
        self.assertTrue(np.allclose(holo, nholo, rtol=1e-5))

        # aberration must actually change the hologram, so the
        # comparison above cannot pass with the mask dropped
        nmethod.spherical = 0.
        plain = nmethod.hologram()
        self.assertFalse(np.allclose(nholo, plain, rtol=1e-5))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
