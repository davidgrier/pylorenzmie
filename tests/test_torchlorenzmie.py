import unittest

import numpy as np

from pylorenzmie.analysis import Mask, Optimizer
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.theory.Aberrated import Aberrated
from pylorenzmie.theory.LorenzMie import LorenzMie

try:
    import torch as _torch
    from pylorenzmie.theory.torchLorenzMie import torchLorenzMie, get_device
    _device = get_device().type          # 'cuda' or 'mps'
except Exception:
    _device = None

try:
    from pylorenzmie.theory.torchLorenzMieBatch import torchLorenzMieBatch
    _batch_available = _device in ('cuda', 'xpu')
except Exception:
    _batch_available = False

# float32 on the GPU against float64 on the CPU
ATOL = 1e-4


@unittest.skipUnless(_device, 'torch with a CUDA or Apple (MPS) GPU '
                              'not available')
class TestTheOldNames(unittest.TestCase):

    def test_the_old_name_warns_and_is_the_new_class(self):
        from pylorenzmie.theory import torchLorenzMie as module
        with self.assertWarns(DeprecationWarning):
            old = module.TorchLorenzMie
        self.assertIs(old, torchLorenzMie)

    def test_the_old_name_of_the_batch_warns_and_is_the_new_class(self):
        if not _batch_available:
            self.skipTest('the batch calculator needs CUDA or XPU')
        from pylorenzmie.theory import torchLorenzMieBatch as module
        with self.assertWarns(DeprecationWarning):
            old = module.TorchLorenzMieBatch
        self.assertIs(old, torchLorenzMieBatch)

    def test_a_name_that_never_existed_is_an_attribute_error(self):
        from pylorenzmie.theory import torchLorenzMie as module
        with self.assertRaises(AttributeError):
            module.NoSuchThing


@unittest.skipUnless(_device, 'torch with a CUDA or Apple (MPS) GPU '
                              'not available')
class TestTorchLorenzMie(unittest.TestCase):

    def setUp(self) -> None:
        self.shape = (64, 64)
        self.model = torchLorenzMie()
        self.model.particle.r_p = [32., 32., 150.]
        self.model.particle.a_p = 0.75
        self.model.particle.n_p = 1.45
        self.model.coordinates = self.model.meshgrid(self.shape)

        self.ref = LorenzMie()
        self.ref.particle.r_p = [32., 32., 150.]
        self.ref.particle.a_p = 0.75
        self.ref.particle.n_p = 1.45
        self.ref.coordinates = self.model.coordinates

    def test_method(self) -> None:
        self.assertIn('torch', self.model.method)
        self.assertIn('numpy', self.model.method)

    def test_hologram_shape(self) -> None:
        h = self.model.hologram()
        npts = self.shape[0] * self.shape[1]
        self.assertEqual(h.shape, (npts,))

    def test_hologram_dtype(self) -> None:
        h = self.model.hologram()
        self.assertEqual(h.dtype, np.float64)

    def test_hologram_positive(self) -> None:
        h = self.model.hologram()
        self.assertTrue(np.all(h > 0.))

    def test_hologram_is_numpy_array(self) -> None:
        h = self.model.hologram()
        self.assertIsInstance(h, np.ndarray)

    def test_hologram_matches_numpy(self) -> None:
        h_torch = self.model.hologram()
        h_np = self.ref.hologram()
        np.testing.assert_allclose(h_torch, h_np, rtol=1e-4, atol=ATOL)

    def test_single_precision_is_accurate(self) -> None:
        '''Large spheres, whose angular functions need cos(theta) near 1,
        and small ones at large heights, whose phase is large.'''
        shape = (201, 201)
        cases = ((0.5, 400., 2e-6),
                 (3., 200., 1e-3),
                 (5., 400., 1e-3))
        for a_p, z_p, atol in cases:
            with self.subTest(a_p=a_p, z_p=z_p):
                for model in (self.model, self.ref):
                    model.particle.r_p = [100., 100., z_p]
                    model.particle.a_p = a_p
                    model.coordinates = self.model.meshgrid(shape)
                np.testing.assert_allclose(self.model.hologram(),
                                           self.ref.hologram(),
                                           rtol=0.,
                                           atol=atol)

    def test_device(self) -> None:
        self.assertEqual(self.model.device.type, _device)

    def test_a_field_is_not_changed_by_later_calls(self) -> None:
        field = self.model.field()
        kept = field.clone()
        self.model.hologram()
        self.model.particle.z_p += 10.
        self.model.field()
        self.assertTrue(_torch.equal(field, kept))

    @unittest.skipIf(_device == 'mps', 'the Metal kernel supports it')
    def test_only_a_polarization_along_x_is_supported(self) -> None:
        self.model.instrument.polarization = 0.5
        with self.assertRaises(NotImplementedError):
            self.model.field()

    def test_spherical_components_are_for_one_particle(self) -> None:
        self.model.particle = [self.model.particle, self.ref.particle]
        with self.assertRaisesRegex(ValueError, 'several particles'):
            self.model.field(cartesian=False)

    def test_field_conventions_match_numpy(self) -> None:
        for kwargs in (dict(), dict(cartesian=False), dict(bohren=False),
                       dict(cartesian=False, bohren=False)):
            with self.subTest(**kwargs):
                f = self.model.field(**kwargs).cpu().numpy()
                np.testing.assert_allclose(f,
                                           self.ref.field(**kwargs),
                                           atol=ATOL)

    def test_particle_below_focal_plane(self) -> None:
        for model in (self.model, self.ref):
            model.particle.z_p = -150.
        np.testing.assert_allclose(self.model.hologram(),
                                   self.ref.hologram(),
                                   atol=ATOL)

    def test_cluster_matches_numpy(self) -> None:
        from pylorenzmie.theory import Cluster, Sphere
        particles = [Sphere(a_p=.5, n_p=1.5, x_p=20., y_p=32., z_p=200.),
                     Sphere(a_p=.7, n_p=1.4, x_p=44., y_p=32., z_p=210.)]
        for model in (self.model, self.ref):
            model.particle = Cluster(particles=list(particles))
        np.testing.assert_allclose(self.model.hologram(),
                                   self.ref.hologram(),
                                   atol=ATOL)

    def test_repeated_calls_follow_the_particle(self) -> None:
        # nothing stale may survive from one call to the next
        rng = np.random.default_rng(0)
        for _ in range(20):
            for model in (self.model, self.ref):
                model.particle.properties = dict(
                    a_p=rng.uniform(.3, 1.2), n_p=rng.uniform(1.4, 1.7))
            self.ref.particle.properties = self.model.particle.properties
            np.testing.assert_allclose(self.model.hologram(),
                                       self.ref.hologram(),
                                       atol=1e-3)

    def test_aberrated_matches_numpy(self) -> None:
        from pylorenzmie.theory import Aberrated
        kwargs = dict(spherical=2., defocus=.5, coma=.3, x_c=40., y_c=20.)
        torch_model = Aberrated(torchLorenzMie)(
            coordinates=self.model.coordinates, **kwargs)
        numpy_model = Aberrated(LorenzMie)(
            coordinates=self.model.coordinates, **kwargs)
        for model in (torch_model, numpy_model):
            model.particle.properties = self.model.particle.properties
        np.testing.assert_allclose(torch_model.hologram(),
                                   numpy_model.hologram(),
                                   atol=ATOL)

    def test_single_particle_fast_path_matches_the_field_route(self) -> None:
        # on Apple GPUs a single particle's hologram is formed in the kernel
        for kwargs in (dict(), dict(bohren=False)):
            fast = self.model.hologram(**kwargs)
            field = self.model.field(**kwargs).cpu()
            slow = (field.real**2 + field.imag**2).sum(0) + 2*field[0].real + 1
            np.testing.assert_allclose(fast,
                                       slow.double().numpy(),
                                       atol=1e-5,
                                       err_msg=str(kwargs))

    def _aberrated_pair(self, **aberrations):
        from pylorenzmie.theory import Aberrated
        models = [Aberrated(cls)(coordinates=self.model.coordinates,
                                 **aberrations)
                  for cls in (torchLorenzMie, LorenzMie)]
        for model in models:
            model.particle.properties = self.model.particle.properties
        return models

    def _coefficient(self, name, peak=10.):
        '''Coefficient [wavelengths] whose phase peaks at ``peak`` rad.

        The field-dependent coefficients are small, because the ray
        coordinate is measured in vacuum wavelengths and the image spans
        many of them; a fixed coefficient would give an enormous phase
        that float32 cannot resolve.
        '''
        numpy_model = self._aberrated_pair(**{name: 1e-9}, x_c=26., y_c=26.)[1]
        r_p = numpy_model.particle.r_p
        unit = np.abs(np.angle(numpy_model._aberration(r_p))).max() / 1e-9
        return peak / unit

    def test_each_aberration_matches_numpy(self) -> None:
        names = ('defocus', 'spherical', 'coma', 'astigmatism', 'distortion')
        for name in names:
            with self.subTest(name):
                torch_model, numpy_model = self._aberrated_pair(
                    **{name: self._coefficient(name)}, x_c=26., y_c=26.)
                # the aberration must matter, or agreement means nothing
                self.assertGreater(
                    np.abs(numpy_model.hologram() -
                           self.ref.hologram()).max(), 100 * ATOL)
                np.testing.assert_allclose(torch_model.hologram(),
                                           numpy_model.hologram(),
                                           atol=ATOL)

    def test_piston_matches_numpy(self) -> None:
        for kwargs in (dict(piston=.7), dict(piston=-1., spherical=3.)):
            with self.subTest(**kwargs):
                torch_model, numpy_model = self._aberrated_pair(**kwargs)
                self.assertGreater(
                    np.abs(numpy_model.hologram() -
                           self.ref.hologram()).max(), 100 * ATOL)
                np.testing.assert_allclose(torch_model.hologram(),
                                           numpy_model.hologram(),
                                           atol=ATOL)

    def test_aberration_center_on_the_particle(self) -> None:
        x_p, y_p = self.model.particle.x_p, self.model.particle.y_p
        torch_model, numpy_model = self._aberrated_pair(spherical=2.,
                                                        coma=.5,
                                                        astigmatism=.3,
                                                        distortion=.2,
                                                        x_c=x_p,
                                                        y_c=y_p)
        np.testing.assert_allclose(torch_model.hologram(),
                                   numpy_model.hologram(),
                                   atol=ATOL)

    def test_aberrated_particle_below_focal_plane(self) -> None:
        torch_model, numpy_model = self._aberrated_pair(
            spherical=2., coma=.5, x_c=10., y_c=50.)
        for model in (torch_model, numpy_model):
            model.particle.z_p = -150.
        np.testing.assert_allclose(torch_model.hologram(),
                                   numpy_model.hologram(),
                                   atol=ATOL)

    def test_aberrated_field_matches_numpy(self) -> None:
        torch_model, numpy_model = self._aberrated_pair(
            spherical=2., coma=.5, x_c=10., y_c=50.)
        for kwargs in (dict(), dict(cartesian=False), dict(bohren=False)):
            with self.subTest(**kwargs):
                np.testing.assert_allclose(
                    torch_model.field(**kwargs).cpu().numpy(),
                    numpy_model.field(**kwargs),
                    atol=ATOL,
                )

    def test_aberrated_hologram_matches_its_field_route(self) -> None:
        # on Apple GPUs hologram() forms the intensity in the kernel
        torch_model, _ = self._aberrated_pair(spherical=2.,
                                              coma=.5,
                                              x_c=10.,
                                              y_c=50.)
        field = torch_model.field().cpu()
        slow = (field.real**2 + field.imag**2).sum(0) + 2*field[0].real + 1
        np.testing.assert_allclose(torch_model.hologram(),
                                   slow.double().numpy(),
                                   atol=1e-5)

    def test_unsupported_device_raises(self) -> None:
        with self.assertRaises(ValueError):
            torchLorenzMie(device='cpu')

    def test_get_device_rejects_unknown_preference(self) -> None:
        with self.assertRaises(ValueError):
            get_device('tpu')

    def test_device_preference_is_honored(self) -> None:
        self.assertEqual(get_device(_device).type, _device)
        self.assertEqual(torchLorenzMie(device=_device).device.type, _device)
        for other in {'cuda', 'xpu', 'mps'} - {_device}:
            with self.assertRaises(RuntimeError):
                get_device(other)

    def test_repr(self) -> None:
        r = repr(self.model)
        self.assertIsInstance(r, str)


@unittest.skipUnless(_device, 'torch with a CUDA or Apple (MPS) GPU '
                              'not available')
class TestTorchFit(unittest.TestCase):
    '''Single-precision fits against double precision.'''

    shape = (201, 201)

    def model(self, cls, **properties):
        model = cls(coordinates=cls.meshgrid(self.shape, corner=(700., 500.)))
        model.instrument.noise = 0.02
        model.properties = {'x_p': 801.3, 'y_p': 598.6, 'z_p': 300.,
                            'a_p': 1.2, 'n_p': 1.45}
        model.properties = properties
        return model

    def test_the_differences_resolve_the_derivatives(self) -> None:
        single = self.model(torchLorenzMie)
        double = self.model(LorenzMie)
        base = single.hologram().copy()
        for name in ('x_p', 'y_p', 'z_p', 'a_p', 'n_p', 'k_p'):
            with self.subTest(name=name):
                value = double.properties[name]
                step = single.diff_steps[name]
                single.properties = {name: value + step}
                difference = (single.hologram() - base) / step
                single.properties = {name: value}
                double.properties = {name: value + 1e-7}
                exact = double.hologram().copy()
                double.properties = {name: value}
                exact = (exact - double.hologram()) / 1e-7
                error = np.linalg.norm(difference - exact)
                # steps in proportion to the values are wrong by 60% here
                self.assertLess(error, 0.1 * np.linalg.norm(exact))

    def test_a_fit_agrees_with_double_precision(self) -> None:
        data = self.model(LorenzMie).hologram().reshape(self.shape)
        data += np.random.default_rng(0).normal(0., 0.02, self.shape)
        hologram = Hologram(data, (700., 500.))
        start = {'x_p': 801., 'y_p': 599., 'z_p': 306.,
                 'a_p': 1.17, 'n_p': 1.46}
        results = []
        for cls in (LorenzMie, torchLorenzMie):
            optimizer = Optimizer(model=self.model(cls, **start))
            optimizer.mask = Mask(fraction=0.25, seed=0)
            results.append(optimizer.optimize(hologram))
        double, single = results
        for name in ('x_p', 'y_p', 'z_p', 'a_p', 'n_p'):
            with self.subTest(name=name):
                self.assertAlmostEqual(single[name],
                                       double[name],
                                       delta=0.1 * double['d' + name])

    def test_an_aberration_that_starts_at_zero_is_fitted(self) -> None:
        # a step relative to zero is too small for single precision
        model = self.model(Aberrated(torchLorenzMie))
        model.spherical = 0.2
        data = model.hologram().reshape(self.shape)
        data += np.random.default_rng(1).normal(0., 0.02, self.shape)
        model.spherical = 0.
        optimizer = Optimizer(model=model)
        optimizer.mask = Mask(fraction=0.25, seed=0)
        optimizer.variables = ['x_p', 'y_p', 'z_p', 'a_p', 'n_p',
                               'spherical']
        result = optimizer.optimize(Hologram(data, (700., 500.)))
        self.assertAlmostEqual(result['spherical'],
                               0.2,
                               delta=3. * result['dspherical'] + 0.01)


@unittest.skipUnless(_batch_available, 'torch/triton/CUDA not available')
class TestTorchLorenzMieBatch(unittest.TestCase):

    def setUp(self) -> None:
        self.shape = (32, 32)
        self.model = torchLorenzMieBatch()
        self.model.coordinates = self.model.meshgrid(self.shape)

        def sphere(x, y, z, a_p, n_p):
            from pylorenzmie.theory import Sphere
            p = Sphere()
            p.r_p = [x, y, z]
            p.a_p = a_p
            p.n_p = n_p
            return p

        self.particle_lists = [
            [sphere(16., 16., 150., 0.75, 1.45)],
            [sphere(10., 20., 200., 1.0,  1.40)],
            [sphere(20., 10., 100., 0.5,  1.50),
             sphere(24., 24., 180., 0.8,  1.42)],
        ]

    def test_batch_hologram_shape(self) -> None:
        B = len(self.particle_lists)
        npts = self.shape[0] * self.shape[1]
        h = self.model.batch_hologram(self.particle_lists)
        self.assertEqual(h.shape, (B, npts))

    def test_batch_hologram_dtype(self) -> None:
        h = self.model.batch_hologram(self.particle_lists)
        self.assertEqual(h.dtype, np.float64)

    def test_batch_hologram_positive(self) -> None:
        h = self.model.batch_hologram(self.particle_lists)
        self.assertTrue(np.all(h > 0.))

    def test_batch_hologram_is_numpy_array(self) -> None:
        h = self.model.batch_hologram(self.particle_lists)
        self.assertIsInstance(h, np.ndarray)

    def test_batch_matches_sequential(self) -> None:
        '''Each row of batch_hologram should match the single-hologram result.'''
        h_batch = self.model.batch_hologram(self.particle_lists)
        for i, plist in enumerate(self.particle_lists):
            self.model.particle = plist
            h_seq = self.model.hologram()
            with self.subTest(i=i):
                np.testing.assert_allclose(h_batch[i], h_seq, rtol=1e-5, atol=1e-7)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
