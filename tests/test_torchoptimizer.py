'''torchOptimizer and the operations of PyTorch for the solver.

The operations and the solver run on the processor wherever torch is
installed; the optimizer needs a GPU that torchLorenzMie computes on.
'''

import subprocess
import sys
import unittest

import numpy as np
from scipy.optimize import least_squares

from pylorenzmie.analysis import Feature, Mask, Optimizer
from pylorenzmie.analysis.devicelm import (NumpyOps, device_least_squares,
                                           matched_scale)
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.lib import LMObject
from pylorenzmie.theory.LorenzMie import LorenzMie

try:
    import torch
    from pylorenzmie.analysis.torchOptimizer import TorchOps, torchOptimizer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from pylorenzmie.theory.torchLorenzMie import get_device, torchLorenzMie
    _device = get_device().type
except Exception:
    _device = None

SHAPE = (101, 101)
TRUTH = dict(x_p=50.3, y_p=49.6, z_p=200., a_p=0.75, n_p=1.45)
START = dict(TRUTH, z_p=203., a_p=0.76)
VARIABLES = ('x_p', 'y_p', 'z_p', 'a_p', 'n_p')
THETA = np.array([1.5, 0.8, 0.2])
STEPS = np.array([1e-6, 1e-6, 1e-6])
TIGHT = dict(xtol=1e-12, ftol=1e-12, gtol=1e-12)


@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestTorchOps(unittest.TestCase):

    def setUp(self):
        self.torch = TorchOps()
        self.numpy = NumpyOps(np)
        self.values = np.random.default_rng(0).normal(0., 2., 1000)

    def tensor(self, dtype=None):
        return torch.as_tensor(self.values, dtype=dtype)

    def test_the_elementwise_operations_agree_with_numpy(self):
        a, v = self.tensor(), self.values
        for name in ('abs', 'sqrt', 'log1p'):
            with self.subTest(name):
                x = np.abs(v) if name != 'abs' else v
                t = torch.as_tensor(x)
                np.testing.assert_allclose(
                    getattr(self.torch, name)(t).numpy(),
                    getattr(self.numpy, name)(x))
        np.testing.assert_allclose(self.torch.maximum(a, 0.5).numpy(),
                                   self.numpy.maximum(v, 0.5))

    def test_the_reductions_agree_with_numpy(self):
        a = self.tensor()
        self.assertAlmostEqual(self.torch.sum(a), self.numpy.sum(self.values))
        median = self.numpy.median(self.values)
        self.assertAlmostEqual(self.torch.median(a), median, delta=0.05)

    def test_wide_has_the_precision_of_the_sums(self):
        a = self.tensor(torch.float32)
        self.assertEqual(self.torch.wide(a).dtype, torch.float64)
        self.assertEqual(TorchOps(torch.float32).wide(a).dtype,
                         torch.float32)

    def test_stack_makes_columns(self):
        columns = [self.tensor(), 2. * self.tensor()]
        stacked = self.torch.stack(columns)
        self.assertEqual(tuple(stacked.shape), (1000, 2))
        np.testing.assert_allclose(stacked[:, 1].numpy(), 2. * self.values)

    def test_to_host_is_a_numpy_array_of_double_precision(self):
        host = self.torch.to_host(self.tensor(torch.float32))
        self.assertIsInstance(host, np.ndarray)
        self.assertEqual(host.dtype, np.float64)

    def test_a_scale_matches_the_spread(self):
        residuals = torch.as_tensor(
            np.random.default_rng(1).normal(0., 3., 100000))
        scale = matched_scale(residuals, self.torch, 1.5, 0.01)
        self.assertAlmostEqual(scale, 4.5, delta=0.1)


@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestTheSolverWithTorch(unittest.TestCase):

    def problem(self):
        t = torch.linspace(0., 4., 400, dtype=torch.float64)
        truth = torch.tensor([2.0, 1.3, 0.4], dtype=torch.float64)
        noise = 0.01
        generator = torch.Generator().manual_seed(0)
        error = noise * torch.randn(400,
                                    generator=generator,
                                    dtype=torch.float64)
        data = truth[0] * torch.exp(-truth[1] * t) + truth[2] + error

        def fun(x, dtype=torch.float64):
            x = torch.as_tensor(x, dtype=torch.float64)
            model = x[0] * torch.exp(-x[1] * t) + x[2]
            return ((model - data) / noise).to(dtype)

        return fun

    def test_the_fit_agrees_with_scipy(self):
        fun = self.problem()
        fit = device_least_squares(fun, THETA, STEPS, ops=TorchOps())
        reference = least_squares(lambda x: fun(x).numpy(),
                                  THETA,
                                  method='lm',
                                  **TIGHT)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, reference.x, rtol=1e-5)

    def test_the_cauchy_loss_agrees_with_numpy(self):
        fun = self.problem()
        torch_fit = device_least_squares(fun,
                                         THETA,
                                         STEPS,
                                         ops=TorchOps(),
                                         scale=2.)
        numpy_fit = device_least_squares(lambda x: fun(x).numpy(),
                                         THETA,
                                         STEPS,
                                         ops=NumpyOps(np),
                                         scale=2.)
        np.testing.assert_allclose(torch_fit.x, numpy_fit.x, rtol=1e-6)
        np.testing.assert_allclose(torch_fit.normal,
                                   numpy_fit.normal,
                                   rtol=1e-6)

    def test_sums_in_single_precision_still_converge(self):
        fun = self.problem()

        def single(x):
            return fun(x, torch.float32)

        fit = device_least_squares(single,
                                   THETA,
                                   STEPS,
                                   ops=TorchOps(torch.float32),
                                   ftol=1e-6)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, [2.0, 1.3, 0.4], atol=0.05)


class TestTheImport(unittest.TestCase):

    def test_analysis_does_not_import_torch(self):
        code = ('import sys, pylorenzmie.analysis; '
                "raise SystemExit('torch' in sys.modules)")
        result = subprocess.run([sys.executable, '-I', '-c', code],
                                capture_output=True,
                                text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(HAS_TORCH and _device,
                     'torch with a CUDA, Intel or Apple GPU not available')
class TestTorchOptimizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model = LorenzMie(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = TRUTH
        clean = model.hologram().reshape(SHAPE)
        noise = np.random.default_rng(0).normal(0., 0.02, SHAPE)
        cls.hologram = Hologram(clean + noise)

    def fit(self, cls, model, **settings):
        model.coordinates = LMObject.meshgrid(SHAPE)
        model.properties = START
        model.instrument.noise = 0.02
        optimizer = cls(model=model)
        optimizer.settings.update(settings)
        return optimizer, optimizer.optimize(self.hologram)

    def same(self, fit, reference, delta=0.1, ratio=0.03):
        for p in VARIABLES:
            error = reference['d' + p]
            self.assertAlmostEqual(fit[p], reference[p], delta=delta * error)
            self.assertAlmostEqual(fit['d' + p] / error, 1., delta=ratio)

    def test_the_hologram_stays_on_the_device(self):
        model = torchLorenzMie(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = TRUTH
        hologram = model.hologram(device=True)
        self.assertIsInstance(hologram, torch.Tensor)
        self.assertEqual(hologram.dtype, torch.float32)
        self.assertEqual(hologram.device.type, model.device.type)
        host = model.hologram()
        self.assertIsInstance(host, np.ndarray)
        np.testing.assert_allclose(hologram.cpu().numpy(), host, atol=1e-5)

    def test_the_default_solver_is_scipy(self):
        optimizer, result = self.fit(torchOptimizer, torchLorenzMie())
        self.assertIsNotNone(optimizer._result.jac)
        _, host = self.fit(Optimizer, LorenzMie())
        self.same(result, host)

    def test_the_device_method_fits_as_scipy_does(self):
        robust = dict(loss='cauchy', f_scale='auto')
        cases = {'least squares': ({}, {}),
                 'robust': (robust, dict(robust, method='trf'))}
        for name, (device, host) in cases.items():
            with self.subTest(name):
                optimizer, fit = self.fit(torchOptimizer,
                                          torchLorenzMie(),
                                          method='device',
                                          **device)
                _, reference = self.fit(Optimizer, LorenzMie(), **host)
                self.same(fit, reference)
                self.assertTrue(fit['success'])
                self.assertIsNone(optimizer._result.jac)
                self.assertEqual(optimizer._result.normal.shape, (5, 5))

    def test_sums_in_single_precision_fit_too(self):
        model = torchLorenzMie()
        model.coordinates = LMObject.meshgrid(SHAPE)
        model.properties = START
        model.instrument.noise = 0.02
        optimizer = torchOptimizer(model=model, sum_dtype=torch.float32)
        optimizer.settings['method'] = 'device'
        fit = optimizer.optimize(self.hologram)
        _, reference = self.fit(Optimizer, LorenzMie())
        self.same(fit, reference, delta=0.2, ratio=0.05)

    def test_the_device_method_does_not_take_what_scipy_does(self):
        def bounds(optimizer):
            optimizer.bounds = {'a_p': (0.5, 1.)}

        cases = {'bounds': bounds,
                 'loss': lambda o: o.settings.update(loss='huber'),
                 'unknown': lambda o: o.settings.update(tr_solver='exact')}
        for name, change in cases.items():
            with self.subTest(name):
                model = torchLorenzMie()
                model.coordinates = LMObject.meshgrid(SHAPE)
                model.properties = START
                optimizer = torchOptimizer(model=model)
                optimizer.settings['method'] = 'device'
                change(optimizer)
                with self.assertRaises(ValueError):
                    optimizer.optimize(self.hologram)

    def test_a_step_that_the_model_does_not_compute_costs_a_penalty(self):
        optimizer, _ = self.fit(torchOptimizer,
                                torchLorenzMie(),
                                method='device')
        values = [optimizer.model.properties[p] for p in optimizer.variables]
        values[optimizer.variables.index('a_p')] = 1000.
        residuals = optimizer._device_residuals(np.array(values))
        self.assertTrue(bool((residuals == 1e6).all()))

    def test_for_model_and_feature_choose_it(self):
        model = torchLorenzMie()
        self.assertIsInstance(Optimizer.for_model(model), torchOptimizer)
        feature = Feature(self.hologram, model=model)
        self.assertIsInstance(feature.optimizer, torchOptimizer)

    def test_the_default_method_is_auto(self):
        optimizer = torchOptimizer(model=torchLorenzMie())
        self.assertEqual(optimizer.settings['method'], 'auto')
        self.assertEqual(Optimizer().settings['method'], 'lm')
        optimizer.robust = True
        self.assertEqual(optimizer.settings['method'], 'auto')
        self.assertEqual(optimizer.settings['loss'], 'cauchy')
        optimizer.robust = False
        self.assertEqual(optimizer.settings['method'], 'auto')

    def test_auto_fits_small_images_with_scipy_and_large_ones_on_device(self):
        cases = ((20000, 'lm'), (10201, 'device'), (5000, 'device'))
        for threshold, solver in cases:
            with self.subTest(threshold=threshold):
                model = torchLorenzMie()
                model.coordinates = LMObject.meshgrid(SHAPE)
                model.properties = START
                model.instrument.noise = 0.02
                optimizer = torchOptimizer(model=model)
                self.assertIsNone(optimizer.solver)
                optimizer.auto_threshold = threshold
                fit = optimizer.optimize(self.hologram)
                self.assertEqual(optimizer.solver, solver)
                self.assertEqual(optimizer.settings['method'], 'auto')
                self.assertEqual(optimizer._result.jac is None,
                                 solver == 'device')
                _, reference = self.fit(Optimizer, LorenzMie())
                self.same(fit, reference)

    def test_auto_falls_back_to_scipy_for_what_the_device_refuses(self):
        def bounds(optimizer):
            optimizer.bounds = {'a_p': (0.5, 1.)}

        def robust(optimizer):
            optimizer.robust = True

        cases = {'bounds': (bounds, 'trf'),
                 'huber': (lambda o: o.settings.update(loss='huber'), 'trf'),
                 'setting': (lambda o: o.settings.update(tr_solver='exact'),
                             'lm'),
                 'cauchy': (robust, 'device')}
        for name, (change, solver) in cases.items():
            with self.subTest(name):
                model = torchLorenzMie()
                model.coordinates = LMObject.meshgrid(SHAPE)
                model.properties = START
                model.instrument.noise = 0.02
                optimizer = torchOptimizer(model=model)
                optimizer.auto_threshold = 1000
                change(optimizer)
                fit = optimizer.optimize(self.hologram)
                self.assertEqual(optimizer.solver, solver)
                self.assertTrue(fit['success'])

    def test_a_chosen_method_is_kept(self):
        for method in ('lm', 'device'):
            with self.subTest(method):
                optimizer, _ = self.fit(torchOptimizer,
                                        torchLorenzMie(),
                                        method=method)
                self.assertEqual(optimizer.solver, method)

    def test_the_method_matches_the_calculator(self):
        self.assertIn(torchOptimizer.method, torchLorenzMie.method)


@unittest.skipUnless(HAS_TORCH and _device == 'mps',
                     'torch with an Apple GPU not available')
class TestTorchOptimizerOnApple(unittest.TestCase):
    '''The method 'device' on the Metal kernel, with sums in single precision.

    A GPU of Apple has no double precision, so the default `sum_dtype` is
    float32; these fits check that the solver still agrees with scipy's.
    '''

    SHAPE = (201, 201)

    def hologram(self, truth, **aberrations):
        from pylorenzmie.theory import Aberrated
        model = Aberrated(LorenzMie)(
            coordinates=LMObject.meshgrid(self.SHAPE),
            **aberrations,
        )
        model.properties = truth
        noise = np.random.default_rng(0).normal(0., 0.02, self.SHAPE)
        return Hologram(model.hologram().reshape(self.SHAPE) + noise)

    def fit(self, cls, calculator, hologram, start, **aberrations):
        from pylorenzmie.theory import Aberrated
        model = Aberrated(calculator)(
            coordinates=LMObject.meshgrid(self.SHAPE),
            **aberrations,
        )
        model.properties = start
        model.instrument.noise = 0.02
        optimizer = cls(model=model)
        if cls is torchOptimizer:
            optimizer.settings['method'] = 'device'
        return optimizer.optimize(hologram)

    def same(self, fit, reference, names, delta, ratio=0.03):
        for p in names:
            error = reference['d' + p]
            self.assertAlmostEqual(fit[p], reference[p], delta=delta * error)
            self.assertAlmostEqual(fit['d' + p] / error, 1., delta=ratio)

    def test_an_aberrated_fit_agrees_with_scipy(self):
        aberrations = dict(spherical=0.3)
        hologram = self.hologram(TRUTH, **aberrations)
        start = dict(TRUTH, z_p=203., a_p=0.76)
        fit = self.fit(torchOptimizer,
                       torchLorenzMie,
                       hologram,
                       start,
                       **aberrations)
        reference = self.fit(Optimizer,
                             LorenzMie,
                             hologram,
                             start,
                             **aberrations)
        self.assertTrue(fit['success'])
        self.same(fit, reference, VARIABLES, delta=0.2)

    def test_a_large_sphere_agrees_with_scipy(self):
        # radius 2 um, index 1.58: the rings are fine and the model is the
        # least precise in single precision (the median error of the fit
        # is a small fraction of its uncertainty, not zero)
        truth = dict(x_p=100.3, y_p=99.6, z_p=200., a_p=2., n_p=1.58)
        start = dict(truth, z_p=203., a_p=2.06)
        hologram = self.hologram(truth)
        fit = self.fit(torchOptimizer, torchLorenzMie, hologram, start)
        reference = self.fit(Optimizer, LorenzMie, hologram, start)
        self.assertTrue(fit['success'])
        self.same(fit, reference, VARIABLES, delta=0.5, ratio=0.05)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
