import unittest

import numpy as np

from pylorenzmie.theory.Spherocylinder import Spherocylinder


class TestSpherocylinder(unittest.TestCase):

    def test_defaults(self):
        particle = Spherocylinder()
        self.assertEqual(particle.a_p, 0.5)
        self.assertEqual(particle.l_p, 2.)
        self.assertEqual(particle.n_p, 1.38)
        self.assertEqual(particle.k_p, 0.)
        self.assertEqual(len(particle), 1)

    def test_properties_are_adjustable_parameters(self):
        particle = Spherocylinder()
        names = set(particle.properties)
        self.assertTrue({'x_p', 'y_p', 'z_p', 'a_p', 'l_p', 'n_p', 'k_p',
                         'theta', 'phi'} <= names)
        particle.properties = {'a_p': 0.4, 'theta': 0.3}
        self.assertEqual(particle.a_p, 0.4)
        self.assertEqual(particle.theta, 0.3)

    def test_length_and_volume(self):
        particle = Spherocylinder(a_p=0.5, l_p=2.)
        self.assertAlmostEqual(particle.length, 3.)
        self.assertAlmostEqual(particle.volume,
                               np.pi * 0.25 * 2. + 4. * np.pi / 24.)
        sphere = Spherocylinder(a_p=0.7, l_p=0.)
        self.assertAlmostEqual(sphere.volume, 4. * np.pi * 0.7**3 / 3.)

    def test_axis(self):
        self.assertTrue(np.allclose(Spherocylinder(theta=0., phi=0.).u,
                                    [1., 0., 0.]))
        self.assertTrue(np.allclose(Spherocylinder(theta=np.pi / 2).u,
                                    [0., 0., 1.]))
        u = Spherocylinder(theta=0.4, phi=-1.1).u
        self.assertAlmostEqual(np.linalg.norm(u), 1.)

    def test_no_mie_coefficients(self):
        with self.assertRaises(TypeError):
            Spherocylinder().ab()


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
