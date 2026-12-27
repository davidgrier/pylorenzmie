'''Fits with cupyOptimizer, with NumPy standing in for CuPy and the GPU.

The stand-in keeps apart the arrays of the device and those of the host, so
that a residual that never left the device, or data that never reached it,
fail the test.
'''

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pylorenzmie.analysis import Optimizer
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.analysis.Mask import Mask
from pylorenzmie.lib import LMObject
from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Sphere import ModelDomainError

SOURCE = Path(__file__).parent.parent / 'analysis' / 'cupyOptimizer.py'
SHAPE = (41, 41)
TRUTH = dict(x_p=20.3, y_p=19.6, z_p=150., a_p=0.75, n_p=1.45)
START = dict(TRUTH, z_p=153., a_p=0.76)


def assert_same_fit(test, fit, reference, variables, delta, ratio):
    '''The values within delta uncertainties, the uncertainties within ratio.'''
    for p in variables:
        error = reference['d' + p]
        test.assertAlmostEqual(fit[p], reference[p], delta=delta * error)
        test.assertAlmostEqual(fit['d' + p] / error, 1., delta=ratio)


class Device(np.ndarray):
    '''An array on the device: only get() brings it to the host.'''

    def get(self):
        return np.array(self)


class StandIn(LorenzMie):
    '''cupyLorenzMie, computing on the host.'''

    method = 'cupy numpy'
    dtype = np.float64
    double_precision = True

    def hologram(self, device=False):
        hologram = super().hologram()
        return hologram.view(Device) if device else hologram


def load_optimizer():
    '''cupyOptimizer, imported with the stand-ins in place of CuPy.'''
    cupy = types.ModuleType('cupy')
    cupy.asarray = lambda a, dtype=None: np.asarray(a, dtype).view(Device)
    cupy.asnumpy = lambda a: np.array(a)
    cupy.ndarray = Device
    cupy.float64 = np.float64
    cupy.full = lambda *args, **kwargs: np.full(*args, **kwargs).view(Device)
    for name in ('abs', 'isfinite', 'log1p', 'maximum', 'median',
                 'sqrt', 'stack', 'sum'):
        setattr(cupy, name, getattr(np, name))
    spec = importlib.util.spec_from_file_location('_stand_in', SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'cupy': cupy}):
        spec.loader.exec_module(module)
    return module.cupyOptimizer


class TestCupyOptimizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cupyOptimizer = staticmethod(load_optimizer())
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = TRUTH
        clean = model.hologram().reshape(SHAPE)
        noise = np.random.default_rng(0).normal(0., 0.05, SHAPE)
        cls.hologram = Hologram(clean + noise)

    def fit(self, cls, **settings):
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = START
        optimizer = cls(model=model, mask=Mask(fraction=0.5, seed=1))
        optimizer.settings.update(settings)
        return optimizer, optimizer.optimize(self.hologram)

    def test_fits_as_the_optimizer_does(self):
        cases = {'lm': {},
                 'robust': dict(method='trf', loss='cauchy', f_scale='auto'),
                 'broyden': dict(method='broyden')}
        for name, settings in cases.items():
            with self.subTest(name):
                optimizer, device = self.fit(self.cupyOptimizer, **settings)
                _, host = self.fit(Optimizer, **settings)
                self.assertIsInstance(optimizer.devicedata, Device)
                self.assertEqual(optimizer.devicedata.size, device['npix'])
                pd.testing.assert_series_equal(device, host)

    def test_a_step_that_the_model_does_not_compute_is_rejected(self):
        optimizer, _ = self.fit(self.cupyOptimizer)
        values = [optimizer.model.properties[p] for p in optimizer.variables]
        values[optimizer.variables.index('a_p')] = 1000.
        residuals = optimizer._residuals(np.array(values))
        self.assertTrue(np.all(residuals == 1e6))

    def device(self, **settings):
        return self.fit(self.cupyOptimizer, method='device', **settings)

    def test_the_device_method_fits_as_scipy_does(self):
        cases = {'least squares': {},
                 'robust': dict(loss='cauchy', f_scale='auto'),
                 'fixed scale': dict(loss='cauchy', f_scale=2.)}
        for name, settings in cases.items():
            with self.subTest(name):
                optimizer, device = self.device(**settings)
                scipy = dict(settings, method='trf') if settings else {}
                _, host = self.fit(Optimizer, **scipy)
                variables = optimizer.variables
                assert_same_fit(self, device, host, variables, 0.05, 0.02)
                ratio = device['redchi'] / host['redchi']
                self.assertAlmostEqual(ratio, 1., delta=1e-3)
                self.assertTrue(device['success'])

    def test_the_device_method_does_not_take_what_scipy_does(self):
        def bounds(optimizer):
            optimizer.bounds = {'a_p': (0.5, 1.)}

        cases = {'bounds': bounds,
                 'loss': lambda o: o.settings.update(loss='huber'),
                 'jac': lambda o: o.settings.update(jac='3-point'),
                 'x_scale': lambda o: o.settings.update(x_scale=1.),
                 'unknown': lambda o: o.settings.update(tr_solver='exact')}
        for name, change in cases.items():
            with self.subTest(name):
                model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
                model.properties = START
                optimizer = self.cupyOptimizer(model=model)
                optimizer.settings['method'] = 'device'
                change(optimizer)
                with self.assertRaises(ValueError):
                    optimizer.optimize(self.hologram)

    def test_the_default_is_still_scipy(self):
        optimizer, device = self.fit(self.cupyOptimizer)
        self.assertNotIn('normal', optimizer.result.index)
        self.assertIsNotNone(optimizer._result.jac)

    def test_the_covariance_comes_from_the_normal_matrix(self):
        optimizer, _ = self.device()
        result = optimizer._result
        self.assertIsNone(result.jac)
        self.assertEqual(result.normal.shape, (5, 5))
        pcov = optimizer._covariance(result)
        np.testing.assert_allclose(pcov @ result.normal @ pcov,
                                   pcov,
                                   rtol=1e-6,
                                   atol=1e-12)

    def test_the_model_is_left_at_the_fit_in_single_precision(self):
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = START
        model.double_precision = False
        optimizer = self.cupyOptimizer(model=model,
                                       mask=Mask(fraction=0.5, seed=1))
        model.double_precision = False
        optimizer.settings['method'] = 'device'
        result = optimizer.optimize(self.hologram)
        self.assertFalse(model.double_precision)
        for p in optimizer.variables:
            self.assertEqual(model.properties[p], result[p])

    def test_a_start_that_the_model_does_not_compute_is_an_error(self):
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = dict(START, a_p=1000.)
        optimizer = self.cupyOptimizer(model=model)
        optimizer.settings['method'] = 'device'
        with self.assertRaises(ModelDomainError):
            optimizer.optimize(self.hologram)

    def test_a_step_that_the_model_does_not_compute_costs_a_penalty(self):
        optimizer, _ = self.device()
        values = [optimizer.model.properties[p] for p in optimizer.variables]
        values[optimizer.variables.index('a_p')] = 1000.
        residuals = optimizer._device_residuals(np.array(values))
        self.assertIsInstance(residuals, Device)
        self.assertTrue(np.all(residuals == 1e6))

    def test_a_start_that_is_not_finite_is_an_error(self):
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = START
        optimizer = self.cupyOptimizer(model=model)
        optimizer.settings['method'] = 'device'
        nan = np.full(SHAPE[0] * SHAPE[1], np.nan).view(Device)
        with patch.object(model, 'hologram', return_value=nan):
            with self.assertRaisesRegex(ModelDomainError, 'not finite'):
                optimizer.optimize(self.hologram)

    def test_a_model_in_double_precision_fits_too(self):
        model = StandIn(coordinates=LMObject.meshgrid(SHAPE))
        model.properties = START
        optimizer = self.cupyOptimizer(model=model,
                                       mask=Mask(fraction=0.5, seed=1),
                                       double_precision=True)
        optimizer.settings['method'] = 'device'
        device = optimizer.optimize(self.hologram)
        self.assertTrue(model.double_precision)
        _, host = self.fit(Optimizer)
        assert_same_fit(self, device, host, optimizer.variables, 0.05, 0.02)

    def test_a_backend_gives_what_the_device_optimizer_needs(self):
        from pylorenzmie.analysis.DeviceOptimizer import DeviceOptimizer
        optimizer = DeviceOptimizer(model=StandIn())
        for hook in (lambda: optimizer.ops,
                     lambda: optimizer._to_device(np.ones(3)),
                     lambda: optimizer._hologram(),
                     lambda: optimizer._full((3,), 0.),
                     lambda: optimizer._all_finite(np.ones(3))):
            with self.assertRaises(NotImplementedError):
                hook()

    def test_the_precision_of_the_model_is_kept(self):
        for double in (True, False):
            with self.subTest(double=double):
                model = StandIn()
                model.double_precision = double
                self.cupyOptimizer(model=model)
                self.assertIs(model.double_precision, double)
                self.cupyOptimizer(model=model, double_precision=not double)
                self.assertIs(model.double_precision, not double)

    def test_an_undetermined_parameter_has_an_infinite_variance(self):
        optimizer, _ = self.fit(self.cupyOptimizer, method='device')
        x = np.linspace(0., 1., 50)
        for columns in ([np.ones(50), x, 0. * x], [np.ones(50), x, 1e6 * x]):
            J = np.column_stack(columns)
            fit = type(optimizer._result)(normal=J.T @ J)
            variance = np.diag(optimizer._covariance(fit))
            self.assertTrue(np.isfinite(variance[0]))
            self.assertTrue(np.isinf(variance[2]))

    def test_setting_the_data_copies_them(self):
        optimizer = self.cupyOptimizer(model=StandIn())
        optimizer.data = np.ones(5)
        self.assertIsInstance(optimizer.devicedata, Device)
        np.testing.assert_array_equal(optimizer.data, np.ones(5))
        optimizer.data = None
        self.assertIsNone(optimizer.devicedata)


try:
    import cupy
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


@unittest.skipUnless(HAS_CUPY, 'cupy not available')
class TestCupyOptimizerOnGPU(unittest.TestCase):
    '''The method 'device' on a GPU, against the optimizer of scipy.'''

    @classmethod
    def setUpClass(cls):
        from pylorenzmie.analysis.cupyOptimizer import cupyOptimizer
        from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie
        cls.cupyOptimizer = cupyOptimizer
        cls.cupyLorenzMie = cupyLorenzMie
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
        return optimizer.optimize(self.hologram)

    def test_the_device_method_fits_as_scipy_does(self):
        robust = dict(loss='cauchy', f_scale='auto')
        cases = {'least squares': ({}, {}),
                 'robust': (robust, dict(robust, method='trf'))}
        variables = ('x_p', 'y_p', 'z_p', 'a_p', 'n_p')
        for name, (device, host) in cases.items():
            with self.subTest(name):
                fit = self.fit(self.cupyOptimizer,
                               self.cupyLorenzMie(),
                               method='device',
                               **device)
                reference = self.fit(Optimizer, LorenzMie(), **host)
                assert_same_fit(self, fit, reference, variables, 0.1, 0.03)
                self.assertTrue(fit['success'])

    def test_the_model_stays_in_single_precision(self):
        model = self.cupyLorenzMie()
        self.fit(self.cupyOptimizer, model, method='device')
        self.assertFalse(model.double_precision)
        self.assertEqual(model.dtype, cupy.float32)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
