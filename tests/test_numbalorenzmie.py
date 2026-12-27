import os
import unittest
from unittest import mock

import numpy as np

from pylorenzmie.theory import Sphere
from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Aberrated import Aberrated

try:
    from pylorenzmie.theory.numbaLorenzMie import numbaLorenzMie
except ImportError:                                  # pragma: no cover
    numbaLorenzMie = None

# holograms are of order one: this is a few hundred ulp
ATOL = 1e-13

ABERRATIONS = (('defocus', 0.3),
               ('spherical', 4.),
               ('coma', 0.2),
               ('astigmatism', 0.3),
               ('distortion', 0.05),
               ('piston', 0.8))


@unittest.skipIf(numbaLorenzMie is None, 'numba is not available')
class TestNumbaLorenzMie(unittest.TestCase):

    def setUp(self):
        self.n = 41
        self.coordinates = LorenzMie.meshgrid((self.n, self.n))
        self.particle = Sphere(a_p=0.75,
                               n_p=1.45,
                               x_p=19.3,
                               y_p=22.1,
                               z_p=180.)

    def models(self, **kwargs):
        numpy = LorenzMie(coordinates=self.coordinates)
        numba = numbaLorenzMie(coordinates=self.coordinates, **kwargs)
        for m in (numpy, numba):
            m.particle = self.particle
        return numpy, numba

    def kdr(self, model):
        k = model.instrument.wavenumber()
        r_p = self.particle.r_p + self.particle.r_0
        return k * (model.coordinates - r_p[:, None])

    def ab(self, model):
        inst = model.instrument
        return self.particle.ab(inst.n_m, inst.wavelength)

    def test_method(self):
        self.assertEqual(numbaLorenzMie.method, 'numba numpy')

    def test_field_matches_numpy(self):
        numpy, numba = self.models()
        kdr, ab = self.kdr(numpy), self.ab(numpy)
        for cartesian in (True, False):
            for bohren in (True, False):
                ref = numpy.lorenzmie(ab,
                                      kdr,
                                      cartesian=cartesian,
                                      bohren=bohren).copy()
                new = numba.lorenzmie(ab,
                                      kdr,
                                      cartesian=cartesian,
                                      bohren=bohren)
                scale = np.abs(ref).max()
                self.assertLess(np.abs(new - ref).max(),
                                1e-10 * scale,
                                (cartesian, bohren))

    def test_large_particle_matches_numpy(self):
        self.particle = Sphere(a_p=3., n_p=1.6, x_p=19.3, y_p=22.1, z_p=300.)
        numpy, numba = self.models()
        kdr, ab = self.kdr(numpy), self.ab(numpy)
        ref = numpy.lorenzmie(ab, kdr).copy()
        new = numba.lorenzmie(ab, kdr)
        self.assertLess(np.abs(new - ref).max(), 1e-10 * np.abs(ref).max())

    def test_special_points(self):
        # on the axis (k rho = 0), above and below, and in the plane of
        # the particle (k z = 0); all outside the sphere, where the
        # partial-wave series applies (k a = 14)
        numpy, numba = self.models()
        ab = self.ab(numpy)
        kdr = np.array([[0., 0., 25., -20., 35.],
                        [0., 0., 0., 30., -10.],
                        [-30., 40., 0., 0., 0.]])
        numpy.coordinates = numba.coordinates = np.zeros((3, 5))
        ref = numpy.lorenzmie(ab, kdr).copy()
        new = numba.lorenzmie(ab, kdr)
        self.assertTrue(np.all(np.isfinite(new)))
        self.assertLess(np.abs(new - ref).max(), 1e-10 * np.abs(ref).max())

    def test_point_at_the_particle_center_gives_nan_not_an_exception(self):
        # k r = 0 divides by zero; Numba's default error model would
        # raise ZeroDivisionError, whereas NumPy returns NaN
        numpy, numba = self.models()
        ab = self.ab(numpy)
        kdr = np.array([[0., 3., 0.],
                        [0., 4., 0.],
                        [0., -60., 25.]])
        numpy.coordinates = numba.coordinates = np.zeros((3, 3))
        with np.errstate(all='ignore'):
            ref = numpy.lorenzmie(ab, kdr).copy()
        new = numba.lorenzmie(ab, kdr)
        self.assertTrue(np.all(np.isnan(new[:, 0])))
        self.assertTrue(np.all(np.isnan(ref[:, 0])))
        for i in (1, 2):
            self.assertLess(np.abs(new[:, i] - ref[:, i]).max(),
                            1e-10 * np.abs(ref[:, i]).max())

    def test_hologram_matches_numpy(self):
        numpy, numba = self.models()
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))

    def test_direct_hologram_is_the_intensity_of_the_field(self):
        # on the axis, above and below the plane of the particle, in both
        # conventions, on one thread and on several
        for particle in (Sphere(a_p=0.75, n_p=1.45, x_p=20., y_p=20.),
                         Sphere(a_p=2., n_p=1.6, k_p=0.01, x_p=-7., y_p=9.)):
            for z_p in (200., -150.):
                for bohren in (True, False):
                    for threshold in (1, 10**9):
                        with self.subTest(a_p=particle.a_p,
                                          z_p=z_p,
                                          bohren=bohren,
                                          threshold=threshold):
                            _, model = self.models()
                            model.particle = particle
                            particle.z_p = z_p
                            model.parallel_threshold = threshold
                            field = model.field(bohren=bohren)
                            field[0] += 1.
                            expected = np.sum(np.abs(field)**2, axis=0)
                            hologram = model.hologram(bohren=bohren)
                            self.assertTrue(np.allclose(hologram,
                                                        expected,
                                                        rtol=0,
                                                        atol=ATOL))

    def test_hologram_uses_the_offset_of_the_particle(self):
        numpy, numba = self.models()
        self.particle.r_0 = np.array([3., -2., 10.])
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))

    def test_hologram_of_a_list_of_one_particle(self):
        _, numba = self.models()
        expected = numba.hologram()
        numba.particle = [self.particle]
        self.assertTrue(np.array_equal(numba.hologram(), expected))

    def test_hologram_belongs_to_the_caller(self):
        _, numba = self.models()
        first = numba.hologram()
        kept = first.copy()
        self.particle.z_p = 100.
        numba.hologram()
        self.assertTrue(np.array_equal(first, kept))

    def test_hologram_at_the_particle_center_is_nan(self):
        _, numba = self.models()
        numba.coordinates = np.array([[5., 30.], [6., 40.]])
        numba.particle = Sphere(a_p=0.75, n_p=1.45, x_p=5., y_p=6., z_p=0.)
        hologram = numba.hologram()
        self.assertTrue(np.isnan(hologram[0]))
        self.assertTrue(np.isfinite(hologram[1]))

    def test_hologram_of_a_subclass_uses_its_field(self):
        class Halved(numbaLorenzMie):
            def scattered_field(self, particle, **kwargs):
                return 0.5 * super().scattered_field(particle, **kwargs)

        class Nothing(numbaLorenzMie):
            def lorenzmie(self, ab, kdr, cartesian=True, bohren=True):
                return np.zeros(kdr.shape, dtype=complex)

        class Doubled(numbaLorenzMie):
            def field(self, **kwargs):
                return 2. * super().field(**kwargs)

        for cls in (Halved, Nothing, Doubled):
            with self.subTest(cls.__name__):
                model = cls(coordinates=self.coordinates)
                model.particle = self.particle
                field = model.field()
                field[0] += 1.
                self.assertTrue(np.allclose(model.hologram(),
                                            np.sum(np.abs(field)**2, axis=0),
                                            rtol=0,
                                            atol=ATOL))

    def test_cluster_hologram_matches_numpy(self):
        second = Sphere(a_p=0.5, n_p=1.58, x_p=10., y_p=12., z_p=210.)
        numpy, numba = self.models()
        numpy.particle = numba.particle = [self.particle, second]
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))

    def test_hologram_of_a_large_sphere_matches_numpy(self):
        # up to the largest radius that the model computes (50 um), with
        # the sphere above the plane of the camera by at least its radius:
        # the Mie sum has thousands of terms, and the recurrences of the two
        # calculators agree to about 1e-9.  Closer than that, the field
        # point is inside the sphere and the sum overflows.
        coordinates = np.array([[0., 5., 12., 30., 60.],
                                [0., 0., 4., -10., 20.]])
        magnification = 0.048
        for a_p, n_p in ((10., 1.4), (30., 1.4), (30., 1.9), (50., 1.4)):
            for height in (1., 2., 4.):
                with self.subTest(a_p=a_p, n_p=n_p, height=height):
                    self.particle = Sphere(a_p=a_p,
                                           n_p=n_p,
                                           z_p=height * a_p / magnification)
                    numpy, numba = self.models()
                    for m in (numpy, numba):
                        m.coordinates = coordinates
                    reference = numpy.hologram()
                    self.assertTrue(np.all(np.isfinite(reference)))
                    self.assertTrue(np.allclose(reference,
                                                numba.hologram(),
                                                rtol=0,
                                                atol=1e-8))

    def test_parallel_matches_serial(self):
        # the kernels agree to rounding: a thread count or a compiler can
        # change the last bit (about 1e-16), far below any noise

        _, serial = self.models()
        _, parallel = self.models()
        serial.parallel = False
        parallel.parallel = True
        parallel.parallel_threshold = 1
        self.assertTrue(np.allclose(serial.hologram(),
                                    parallel.hologram(),
                                    rtol=0,
                                    atol=ATOL))

    def test_threshold_does_not_change_the_result(self):
        _, a = self.models()
        _, b = self.models()
        a.parallel_threshold = 1
        b.parallel_threshold = 10**9
        self.assertTrue(np.allclose(a.hologram(),
                                    b.hologram(),
                                    rtol=0,
                                    atol=ATOL))

    def test_concurrent_calls_from_threads_are_safe(self):
        # Numba's workqueue threading layer aborts the process if two
        # Python threads enter a parallel region at the same time
        from concurrent.futures import ThreadPoolExecutor
        _, reference = self.models()
        reference.parallel_threshold = 1
        expected = reference.hologram().copy()

        def work(_):
            _, m = self.models()
            m.parallel_threshold = 1
            for _ in range(10):
                h = m.hologram()
            return np.array_equal(h, expected)

        with ThreadPoolExecutor(6) as pool:
            self.assertTrue(all(pool.map(work, range(12))))

    @unittest.skipUnless(hasattr(os, 'fork'), 'fork is not available')
    def test_forked_child_after_a_parallel_region_does_not_hang(self):
        # Numba's OpenMP threading layers hang if a forked child enters
        # a parallel region after its parent has used one
        import multiprocessing
        import importlib
        # the package namespace holds the class of the same name
        module = importlib.import_module(
            'pylorenzmie.theory.numbaLorenzMie')
        _, parent = self.models()
        parent.parallel_threshold = 1
        expected = parent.hologram().copy()
        context = multiprocessing.get_context('fork')
        queue = context.Queue()

        def child():
            _, m = self.models()
            m.parallel_threshold = 1
            same = np.allclose(m.hologram(), expected, rtol=0, atol=ATOL)
            queue.put((bool(same), module._FORKED))

        process = context.Process(target=child)
        process.start()
        process.join(timeout=120)
        hung = process.is_alive()
        if hung:
            process.terminate()
            process.join()
        self.assertFalse(hung, 'forked child hung in a parallel region')
        self.assertEqual(process.exitcode, 0)
        equal, forked = queue.get(timeout=5)
        self.assertTrue(equal)
        self.assertTrue(forked, 'the child did not register the fork')
        self.assertFalse(module._FORKED, 'the parent was marked as forked')

    def test_parallel_is_the_default(self):
        self.assertTrue(numbaLorenzMie.parallel)
        self.assertGreater(numbaLorenzMie.parallel_threshold, 0)

    def test_parallel_flag_can_be_set_per_instance_and_per_class(self):
        _, a = self.models()
        _, b = self.models()
        a.parallel = False
        self.assertTrue(b.parallel)
        self.assertFalse(a.parallel)

    def test_kdr_with_a_different_number_of_points(self):
        # the buffers belong to the coordinates; other sizes are allowed
        numpy, numba = self.models()
        subset = self.coordinates[:, ::7]
        reference = LorenzMie(coordinates=subset)
        reference.particle = self.particle
        kdr, ab = self.kdr(reference), self.ab(reference)
        ref = reference.lorenzmie(ab, kdr).copy()
        new = numba.lorenzmie(ab, kdr)
        self.assertEqual(new.shape, kdr.shape)
        self.assertLess(np.abs(new - ref).max(), 1e-10 * np.abs(ref).max())

    def test_noncontiguous_kdr(self):
        numpy, numba = self.models()
        ab = self.ab(numpy)
        big = np.asfortranarray(self.kdr(numpy))
        ref = numpy.lorenzmie(ab, np.ascontiguousarray(big)).copy()
        new = numba.lorenzmie(ab, big)
        self.assertLess(np.abs(new - ref).max(), 1e-10 * np.abs(ref).max())

    def test_unused_buffers_are_released(self):
        _, numba = self.models()
        self.assertEqual(numba.buffers[0].size, 0)
        self.assertEqual(numba.buffers[1].size, 0)
        self.assertEqual(numba.buffers[2].shape, (3, self.n * self.n))
        self.assertEqual(numba.buffers[3].shape, (3, self.n * self.n))

    def test_aberrated_numba_matches_aberrated_numpy(self):
        numpy = Aberrated(LorenzMie)(coordinates=self.coordinates,
                                     spherical=4.,
                                     defocus=2.)
        numba = Aberrated(numbaLorenzMie)(coordinates=self.coordinates,
                                          spherical=4.,
                                          defocus=2.)
        for m in (numpy, numba):
            m.particle = self.particle
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))

    def aberrated(self, base, **aberrations):
        model = Aberrated(base)(coordinates=self.coordinates, **aberrations)
        model.particle = self.particle
        return model

    def test_each_aberration_matches_numpy(self):
        center = dict(x_c=5., y_c=-12.)
        cases = [{name: value, **center} for name, value in ABERRATIONS]
        cases += [{}, dict(ABERRATIONS), {**dict(ABERRATIONS), **center}]
        self.particle.r_0 = np.array([1., -2., 5.])
        for aberrations in cases:
            numpy = self.aberrated(LorenzMie, **aberrations)
            numba = self.aberrated(numbaLorenzMie, **aberrations)
            for bohren in (True, False):
                for threshold in (1, 10**9):
                    with self.subTest(**aberrations,
                                      bohren=bohren,
                                      threshold=threshold):
                        numba.parallel_threshold = threshold
                        self.assertTrue(np.allclose(
                            numpy.hologram(bohren=bohren),
                            numba.hologram(bohren=bohren),
                            rtol=0,
                            atol=1e-10))

    def test_the_kernel_computes_an_aberrated_hologram(self):
        # without the field, whose mask NumPy computes
        model = self.aberrated(numbaLorenzMie, **dict(ABERRATIONS))
        with mock.patch.object(numbaLorenzMie, 'field') as field:
            model.hologram()
            field.assert_not_called()

    def test_aberrated_cluster_matches_numpy(self):
        numpy = self.aberrated(LorenzMie, **dict(ABERRATIONS))
        numba = self.aberrated(numbaLorenzMie, **dict(ABERRATIONS))
        second = Sphere(a_p=0.5, n_p=1.58, x_p=10., y_p=12., z_p=210.)
        numpy.particle = numba.particle = [self.particle, second]
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))

    def test_aberrated_models_that_change_the_field_use_it(self):
        class Halved(numbaLorenzMie):
            def scattered_field(self, particle, **kwargs):
                return 0.5 * super().scattered_field(particle, **kwargs)

        class HalvedAfter(Aberrated(numbaLorenzMie)):
            def scattered_field(self, particle, **kwargs):
                return 0.5 * super().scattered_field(particle, **kwargs)

        class OwnMask(Aberrated(numbaLorenzMie)):
            def _aberration(self, r_p):
                return 0.5

        for cls in (Aberrated(Halved), HalvedAfter, OwnMask):
            with self.subTest(cls.__qualname__):
                model = cls(coordinates=self.coordinates, spherical=2.)
                model.particle = self.particle
                field = model.field()
                field[0] += 1.
                self.assertTrue(np.allclose(model.hologram(),
                                            np.sum(np.abs(field)**2, axis=0),
                                            rtol=0,
                                            atol=ATOL))

    def test_piston_numba_matches_numpy(self):
        numpy = Aberrated(LorenzMie)(coordinates=self.coordinates,
                                     piston=0.8,
                                     spherical=2.)
        numba = Aberrated(numbaLorenzMie)(coordinates=self.coordinates,
                                          piston=0.8,
                                          spherical=2.)
        for m in (numpy, numba):
            m.particle = self.particle
        self.assertTrue(np.allclose(numpy.hologram(),
                                    numba.hologram(),
                                    rtol=0,
                                    atol=1e-10))


if __name__ == '__main__':
    unittest.main()
