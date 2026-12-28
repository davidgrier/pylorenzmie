import copy
import threading
import unittest

import numpy as np

from pylorenzmie.analysis import Optimizer
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.theory import Instrument, LorenzMie, ModelDomainError, Sphere
from pylorenzmie.theory.Spherocylinder import Spherocylinder

try:
    from pylorenzmie.theory import _capsulefield, _tmatrix
    from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
        AberratedTMatrixLorenzMie)
    from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
except ImportError:                                  # pragma: no cover
    TMatrixLorenzMie = None


def close(a, b, rtol=0., atol=1e-12):
    return np.allclose(a, b, rtol=rtol, atol=atol)


SHAPE = {'x_p': 20., 'y_p': 21., 'z_p': 200., 'a_p': 0.43, 'l_p': 1.5,
         'n_p': 1.39, 'theta': 0.5, 'phi': -1.1}


def instrument():
    return Instrument(magnification=0.1, wavelength=0.447, n_m=1.34)


@unittest.skipIf(TMatrixLorenzMie is None, 'numba is not available')
class TestTMatrix(unittest.TestCase):
    '''The T-matrix of a sphere is the Mie coefficients.'''

    def test_sphere_limit(self):
        k = 2. * np.pi * 1.34 / 0.447
        a, n_p, nmax = 0.5, 1.38, 14
        profile = _tmatrix.capsule_profile(a, 0., 60)
        blocks = _tmatrix.tmatrix(nmax, k, k * n_p / 1.34, profile)
        ab = Sphere(a_p=a, n_p=n_p).ab(1.34, 0.447)
        for m in (0, 1, 3, -2):
            orders, T = blocks[m]
            N = len(orders)
            self.assertTrue(close(np.diag(T)[:N], -ab[orders, 1], 1e-8))
            self.assertTrue(close(np.diag(T)[N:], -ab[orders, 0], 1e-8))
            off = T - np.diag(np.diag(T))
            self.assertLess(abs(off).max(), 1e-10)

    def test_dense_plane_wave_is_the_dictionary(self):
        khat = np.array([0.3, -0.2, 0.9])
        khat /= np.linalg.norm(khat)
        ehat = np.cross(khat, [0., 1., 0.])
        ehat /= np.linalg.norm(ehat)
        nmax = 9
        alpha, beta = _capsulefield.plane_wave_dense(nmax, khat, ehat)
        blocks = _capsulefield.plane_wave_coeffs(nmax, khat, ehat)
        self.assertEqual(sorted(blocks), list(range(-nmax, nmax + 1)))
        for m, (ns, c) in blocks.items():
            self.assertTrue(close(c[:len(ns)], alpha[m + nmax, ns]))
            self.assertTrue(close(c[len(ns):], beta[m + nmax, ns]))

    def test_a_plane_wave_along_the_axis_has_only_m_of_one(self):
        nmax = 8
        blocks = _capsulefield.plane_wave_coeffs(
            nmax, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        for m, (_ns, c) in blocks.items():
            if abs(m) == 1:
                self.assertGreater(abs(c).max(), 0.1)
            else:
                self.assertLess(abs(c).max(), 1e-6)

    def test_assembly_agrees_with_the_integrals_term_by_term(self):
        # the sum over eight terms made as one product is the integral of
        # the reciprocity form; a sphere checks it at every order
        k = 2. * np.pi * 1.34 / 0.447
        profile = _tmatrix.capsule_profile(0.45, 0., 70)
        for n_p in (1.38, 1.42):
            blocks = _tmatrix.tmatrix(12, k, k * n_p / 1.34, profile)
            ab = Sphere(a_p=0.45, n_p=n_p).ab(1.34, 0.447)
            orders, T = blocks[2]
            N = len(orders)
            self.assertTrue(close(np.diag(T)[:N], -ab[orders, 1], 1e-8))

    def test_symmetry_of_blocks(self):
        k = 2. * np.pi * 1.34 / 0.447
        profile = _tmatrix.capsule_profile(0.4, 1., 60)
        blocks = _tmatrix.tmatrix(12, k, k * 1.38 / 1.34, profile)
        orders, T = blocks[2]
        N = len(orders)
        S = np.diag(np.r_[np.ones(N), -np.ones(N)])
        self.assertTrue(np.allclose(blocks[-2][1], S @ T @ S))

    def test_profile_is_a_closed_surface(self):
        theta, weights, r, dr = _tmatrix.capsule_profile(0.5, 2., 40)
        # the area of revolution of r(theta) is the area of the particle
        area = np.sum(weights * 2. * np.pi * r * np.sin(theta)
                      * np.sqrt(r**2 + dr**2))
        expected = 2. * np.pi * 0.5 * 2. + 4. * np.pi * 0.25
        self.assertAlmostEqual(area, expected, places=10)

    def test_bessel_tables(self):
        from scipy.special import spherical_jn, spherical_yn
        x = np.array([0.7, 3.14159265358979, 12., 31.])
        j, y = _tmatrix.spherical_bessel_tables(20, x)
        for n in (0, 1, 5, 20):
            self.assertTrue(close(j[n], spherical_jn(n, x), 1e-10, 1e-14))
            self.assertTrue(close(y[n], spherical_yn(n, x), 1e-10, 1e-14))


@unittest.skipIf(TMatrixLorenzMie is None, 'numba is not available')
class TestAberratedTMatrixLorenzMie(unittest.TestCase):

    def test_a_rod_of_no_length_is_an_aberrated_sphere(self):
        from pylorenzmie.theory import AberratedLorenzMie
        coordinates = TMatrixLorenzMie.meshgrid((41, 41))
        for z_p in (60., -60.):
            holograms = []
            for cls in (AberratedLorenzMie, AberratedTMatrixLorenzMie):
                model = cls(coordinates=coordinates, spherical=1.2)
                model.properties = {'x_p': 20., 'y_p': 19., 'z_p': z_p,
                                    'a_p': 0.5, 'n_p': 1.42}
                if cls is AberratedTMatrixLorenzMie:
                    model.properties = {'l_p': 0.}
                holograms.append(model.hologram())
            sphere, rod = holograms
            self.assertLess(np.max(np.abs(rod - sphere)), 1e-6)

    def test_it_can_be_pickled(self):
        import pickle
        model = AberratedTMatrixLorenzMie(spherical=1.2)
        self.assertEqual(pickle.loads(pickle.dumps(model)).spherical, 1.2)


@unittest.skipIf(TMatrixLorenzMie is None, 'numba is not available')
class TestTMatrixLorenzMie(unittest.TestCase):

    def setUp(self):
        self.coordinates = LorenzMie.meshgrid((41, 41))

    def model(self, **kwargs):
        particle = Spherocylinder()
        particle.properties = {**SHAPE, **kwargs}
        return TMatrixLorenzMie(coordinates=self.coordinates,
                                particle=particle,
                                instrument=instrument())

    def test_default_particle(self):
        model = TMatrixLorenzMie(coordinates=self.coordinates)
        self.assertIsInstance(model.particle, Spherocylinder)
        self.assertIn('numpy', model.method)

    def test_sphere_limit_is_the_hologram_of_a_sphere(self):
        model = self.model(l_p=0., a_p=0.5, n_p=1.45)
        particle = Sphere(x_p=20., y_p=21., z_p=200., a_p=0.5, n_p=1.45)
        sphere = LorenzMie(coordinates=self.coordinates,
                           particle=particle,
                           instrument=instrument())
        self.assertLess(abs(model.hologram() - sphere.hologram()).max(),
                        1e-6)

    def test_a_sphere_has_no_orientation(self):
        model = self.model(l_p=0., a_p=0.5)
        reference = model.hologram().copy()
        model.particle.properties = {'theta': -1.2, 'phi': 0.4}
        self.assertLess(abs(model.hologram() - reference).max(), 1e-6)

    def test_the_axis_is_a_director(self):
        model = self.model()
        reference = model.hologram().copy()
        model.particle.properties = {'theta': -0.5, 'phi': -1.1 + np.pi}
        self.assertLess(abs(model.hologram() - reference).max(), 1e-6)

    def test_orientation_matters(self):
        model = self.model(theta=0.)
        reference = model.hologram().copy()
        model.particle.phi = 0.
        self.assertGreater(abs(model.hologram() - reference).max(), 1e-2)

    def test_serial_and_parallel_agree(self):
        model = self.model()
        model.parallel_threshold = 0
        parallel = model.hologram().copy()
        model.parallel = False
        self.assertTrue(close(model.hologram(), parallel))

    def test_the_interpolated_field_is_the_field(self):
        pixels = LorenzMie.meshgrid((81, 90), corner=(30, 10))
        some = np.random.default_rng(0).permutation(pixels.shape[1])[:2000]
        for coordinates in (pixels, pixels[:, some]):
            for z_p in (250., -250.):
                model = self.model(x_p=60., y_p=62., z_p=z_p)
                model.coordinates = coordinates
                field = model.field()
                self.assertIsNotNone(model._grid)
                model.interpolate = False
                exact = model.field()
                error = np.max(np.abs(field - exact))
                self.assertLess(error / np.max(np.abs(exact)), 1e-7)

    def test_the_field_near_the_focal_plane_is_not_interpolated(self):
        model = self.model(x_p=20., y_p=20., z_p=5.)
        model.hologram()
        self.assertIsNone(model._grid)

    def test_the_interpolation_follows_the_coordinates(self):
        model = self.model(x_p=40., y_p=40., z_p=250.)
        model.coordinates = LorenzMie.meshgrid((81, 81))
        first = model.hologram().reshape(81, 81)
        model.coordinates = LorenzMie.meshgrid((61, 61), corner=(10, 15))
        second = model.hologram().reshape(61, 61)
        self.assertLess(np.max(np.abs(first[15:76, 10:71] - second)), 1e-7)

    def test_accuracy_of_the_truncation(self):
        model = self.model()
        model.hologram()
        self.assertIsNotNone(model.nmax)
        self.assertLess(model.accuracy, 1e-3)
        reference = model.hologram().copy()
        model.fixed_nmax = model.nmax + 2
        self.assertLess(abs(model.hologram() - reference).max(), 1e-3)
        self.assertEqual(model.nmax, model.fixed_nmax)

    def test_cache_is_bounded(self):
        model = self.model()
        model.cache_size = 2
        for a_p in (0.40, 0.41, 0.42, 0.43):
            model.particle.a_p = a_p
            model.hologram()
        self.assertEqual(len(model._tcache), 2)

    def test_a_move_does_not_rebuild_the_tmatrix(self):
        model = self.model()
        model.hologram()
        model.particle.properties = {'x_p': 22., 'theta': 0.2}
        model.hologram()
        self.assertEqual(len(model._tcache), 1)

    def test_two_threads_do_not_abort_numba(self):
        # a fit runs in a thread while the window computes a preview in
        # another: Numba's default threading layer aborts the process if two
        # threads enter a parallel region at once
        errors = []

        def work(a_p):
            try:
                model = self.model(a_p=a_p)
                model.parallel_threshold = 0
                for i in range(15):
                    model.particle.l_p = 1.5 + 0.01 * i
                    model.hologram()
            except Exception as error:         # pragma: no cover
                errors.append(error)

        threads = [threading.Thread(target=work, args=(a,))
                   for a in (0.40, 0.45)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])

    def test_deepcopy(self):
        model = self.model()
        reference = model.hologram().copy()
        clone = copy.deepcopy(model)
        self.assertTrue(close(clone.hologram(), reference))

    def test_a_rod_of_no_length_is_a_sphere_on_both_sides_of_focus(self):
        instrument = Instrument(wavelength=0.64,
                                magnification=0.173,
                                n_m=1.33,
                                polarization=0.3)
        coordinates = TMatrixLorenzMie.meshgrid((41, 41))
        for z_p in (100., 20., -20., -100.):
            with self.subTest(z_p=z_p):
                place = {'x_p': 20., 'y_p': 18., 'z_p': z_p,
                         'a_p': 0.5, 'n_p': 1.45}
                sphere = LorenzMie(coordinates=coordinates,
                                   instrument=instrument)
                sphere.particle = Sphere(**place)
                rod = TMatrixLorenzMie(coordinates=coordinates,
                                       instrument=instrument)
                rod.particle.properties = {**place, 'l_p': 0.}
                np.testing.assert_allclose(rod.hologram(),
                                           sphere.hologram(),
                                           atol=1e-9)

    def test_diff_steps_are_declared(self):
        steps = TMatrixLorenzMie.diff_steps
        for name in ('a_p', 'l_p', 'n_p'):
            self.assertGreater(steps[name], 1e-6)

    def test_refuses_what_it_cannot_compute(self):
        for properties in ({'a_p': -0.1}, {'a_p': 2.0, 'l_p': 2.},
                           {'n_p': 0.}):
            with self.assertRaises(ModelDomainError):
                self.model(**properties).hologram()

    def test_refuses_a_field_that_does_not_converge(self):
        # k r_max = 34.8 is below max_size, and the field of this shape
        # still changes by 6% between orders in double precision
        model = self.model(a_p=0.5, l_p=2.7)
        with self.assertRaisesRegex(ModelDomainError, 'converge'):
            model.hologram()
        self.assertGreater(model.accuracy, model.max_error)

    def test_a_refused_order_is_not_reused(self):
        model = self.model(a_p=0.5, l_p=2.7)
        for _ in range(2):
            with self.assertRaises(ModelDomainError):
                model.hologram()
        model.particle.l_p = 2.69           # close, so the order is reused
        with self.assertRaises(ModelDomainError):
            model.hologram()

    def test_fix_order_refuses_it_too(self):
        model = self.model(a_p=0.5, l_p=2.7)
        with self.assertRaises(ModelDomainError):
            model.fix_order()
        self.assertIsNone(model.fixed_nmax)

    def test_a_looser_limit_accepts_it(self):
        model = self.model(a_p=0.5, l_p=2.7)
        model.max_error = 1.
        self.assertTrue(np.isfinite(model.hologram()).all())

    def test_refuses_other_particles(self):
        model = TMatrixLorenzMie(coordinates=self.coordinates,
                                 particle=Sphere())
        with self.assertRaises(TypeError):
            model.hologram()

    def test_refuses_other_field_conventions(self):
        model = self.model()
        with self.assertRaises(NotImplementedError):
            model.field(cartesian=False)
        with self.assertRaises(NotImplementedError):
            model.hologram(bohren=False)

    def test_absorbing_particle(self):
        clear = self.model().hologram().copy()
        absorbing = self.model(k_p=0.01).hologram()
        self.assertTrue(np.all(np.isfinite(absorbing)))
        self.assertGreater(abs(absorbing - clear).max(), 1e-5)

    def test_fit_recovers_the_particle(self):
        true = self.model()
        data = true.hologram().copy()
        start = {'x_p': 20.4, 'y_p': 20.7, 'z_p': 204., 'theta': 0.45,
                 'phi': -1.05}
        model = self.model(**start)
        optimizer = Optimizer(model=model)
        free = ['x_p', 'y_p', 'z_p', 'theta', 'phi']
        optimizer.fixed = [p for p in model.properties if p not in free]
        result = optimizer.optimize(Hologram(data.reshape(41, 41)))
        for name in free:
            expected = true.properties[name]
            delta = 2e-3 * max(1., abs(expected))
            self.assertAlmostEqual(result[name], expected, delta=delta)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
