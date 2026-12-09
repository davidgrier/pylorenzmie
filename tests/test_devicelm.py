'''The solver of the method 'device', with NumPy in place of the GPU.

The same algorithm runs on the processor, so that it is checked against
scipy on every machine.
'''

import unittest

import numpy as np
from scipy.optimize import least_squares

from pylorenzmie.analysis.devicelm import (ArrayOps, NumpyOps,
                                           device_least_squares,
                                           matched_scale)

START = np.array([1.5, 0.8, 0.2])
STEPS = np.array([1e-6, 1e-6, 1e-6])
OPS = NumpyOps(np)
TIGHT = dict(xtol=1e-12, ftol=1e-12, gtol=1e-12)


class Decay:
    '''Residuals of a decaying exponential on an offset, with noise.'''

    truth = np.array([2.0, 1.3, 0.4])

    def __init__(self, noise=0.01, outliers=0, dtype=np.float64):
        self.t = np.linspace(0., 4., 400)
        self.noise = noise
        self.dtype = dtype
        error = np.random.default_rng(0).normal(0., noise, self.t.size)
        self.data = self.model(self.truth) + error
        self.data[:outliers] += 1.
        self.calls = 0

    def model(self, x):
        return x[0] * np.exp(-x[1] * self.t) + x[2]

    def fun(self, x):
        self.calls += 1
        residuals = (self.model(x) - self.data) / self.noise
        return residuals.astype(self.dtype)


def solve(problem, **kwargs):
    return device_least_squares(problem.fun,
                                kwargs.pop('start', START),
                                STEPS,
                                ops=OPS,
                                **kwargs)


class TestDeviceLeastSquares(unittest.TestCase):

    def test_least_squares_agrees_with_scipy(self):
        problem = Decay()
        fit = solve(problem)
        reference = least_squares(problem.fun,
                                  START,
                                  method='lm',
                                  **TIGHT)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, reference.x, rtol=1e-5)
        self.assertAlmostEqual(fit.cost, reference.cost, delta=1e-6)

    def test_the_covariance_is_that_of_the_jacobian(self):
        problem = Decay()

        fit = solve(problem)
        jacobian = least_squares(problem.fun, fit.x, method='lm').jac
        np.testing.assert_allclose(fit.normal,
                                   jacobian.T @ jacobian,
                                   rtol=1e-4)

    def test_the_covariance_can_be_left_out(self):
        problem = Decay()
        fit = solve(problem, covariance=False)
        self.assertIsNone(fit.normal)
        np.testing.assert_allclose(fit.x, solve(problem).x)

    def test_cauchy_loss_agrees_with_scipy(self):
        problem = Decay(outliers=20)
        reference = least_squares(problem.fun,
                                  START,
                                  method='trf',
                                  loss='cauchy',
                                  f_scale=2.,
                                  x_scale='jac',
                                  **TIGHT)
        fit = solve(problem, scale=2., **TIGHT)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, reference.x, rtol=1e-4)
        self.assertAlmostEqual(fit.cost, reference.cost, delta=1e-6)
        # the weights of the modified Jacobian of scipy
        np.testing.assert_allclose(fit.normal,
                                   reference.jac.T @ reference.jac,
                                   rtol=1e-3)

    def test_a_robust_fit_resists_outliers(self):
        problem = Decay(outliers=20)
        least = solve(problem)
        robust = solve(problem, scale=2.)
        error = lambda fit: np.abs(fit.x - problem.truth).max()
        self.assertLess(error(robust), 0.1 * error(least))

    def test_single_precision_residuals_converge(self):
        problem = Decay(dtype=np.float32)
        fit = solve(problem, ftol=1e-8)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, solve(Decay()).x, rtol=1e-3)

    def test_the_result_stays_on_the_host_but_the_jacobian(self):
        fit = solve(Decay())
        self.assertIsNone(fit.jac)
        self.assertEqual(fit.normal.shape, (3, 3))
        self.assertIsInstance(fit.fun, np.ndarray)
        self.assertEqual(fit.fun.dtype, np.float64)
        self.assertEqual(fit.fun.shape, (400,))

    def test_max_nfev_stops_the_fit(self):
        problem = Decay()
        fit = solve(problem, max_nfev=6)
        self.assertFalse(fit.success)
        self.assertEqual(fit.status, 0)
        # the Jacobians that are under way, and that of the covariance, finish
        self.assertLessEqual(fit.nfev, 6 + 3 * len(STEPS))

    def test_a_start_at_the_minimum_stops_at_once(self):
        problem = Decay(noise=0.01)
        first = solve(problem)
        fit = solve(problem, start=first.x, ftol=1e-12)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, first.x, rtol=1e-4)

    def test_a_step_that_is_not_finite_is_rejected(self):
        problem = Decay()
        fun = problem.fun

        def guarded(x):
            return np.full(400, np.nan) if x[1] < 0.5 else fun(x)

        fit = device_least_squares(guarded,
                                   np.array([1.5, 0.9, 0.2]),
                                   STEPS,
                                   ops=OPS)
        self.assertTrue(np.isfinite(fit.cost))
        np.testing.assert_allclose(fit.x, solve(problem).x, rtol=1e-4)


class TestTheStepsOfTheFit(unittest.TestCase):

    def test_steps_that_do_worse_are_rejected_and_damped(self):
        # Rosenbrock's valley: Gauss-Newton alone overshoots
        calls = []

        def rosenbrock(x):
            calls.append(x.copy())
            return np.array([10. * (x[1] - x[0]**2), 1. - x[0]])

        start = np.array([-1.2, 1.])
        fit = device_least_squares(rosenbrock,
                                   start,
                                   np.array([1e-7, 1e-7]),
                                   ops=OPS,
                                   **TIGHT)
        reference = least_squares(rosenbrock, start, method='lm', **TIGHT)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, [1., 1.], atol=1e-5)
        np.testing.assert_allclose(fit.x, reference.x, atol=1e-5)
        self.assertGreater(fit.nfev, 3 * fit.njev)  # trial steps were made

    def test_a_large_xtol_stops_the_fit_by_the_step(self):
        fit = solve(Decay(), xtol=1e-1)
        self.assertEqual(fit.status, 2)
        self.assertTrue(fit.success)

    def test_a_jacobian_that_is_not_finite_is_a_failure(self):
        fun = Decay().fun

        def broken(x):
            return fun(x) * (np.nan if x[2] > START[2] else 1.)

        fit = solve(Decay(), start=START)    # the problem is sound
        self.assertTrue(fit.success)
        fit = device_least_squares(broken,
                                   START,
                                   STEPS,
                                   ops=OPS)
        self.assertEqual(fit.status, -1)
        self.assertFalse(fit.success)

    def test_steps_that_are_all_rejected_end_the_fit(self):
        fun = Decay().fun
        calls = []

        def only_the_first_jacobian(x):
            calls.append(1)
            return fun(x) * (1. if len(calls) <= 1 + len(STEPS) else np.nan)

        fit = device_least_squares(only_the_first_jacobian,
                                   START,
                                   STEPS,
                                   ops=OPS,
                                   xtol=0.)
        self.assertEqual(fit.status, 2)
        np.testing.assert_allclose(fit.x, START)

    def test_a_fit_that_predicts_no_gain_stops_in_single_precision(self):
        # the noise of the residuals is far above ftol
        problem = Decay(dtype=np.float32)
        fit = solve(problem, ftol=1e-12, xtol=0., gtol=0.)
        self.assertTrue(fit.success)
        self.assertIn(fit.status, (1, 2))


class TestTheOperations(unittest.TestCase):

    def test_a_library_gives_the_operations(self):
        ops = ArrayOps()
        for name in ('wide', 'sum', 'log1p', 'sqrt', 'abs', 'median',
                     'to_host'):
            with self.subTest(name):
                with self.assertRaises(NotImplementedError):
                    getattr(ops, name)(np.ones(3))
        with self.assertRaises(NotImplementedError):
            ops.stack([np.ones(3)])
        with self.assertRaises(NotImplementedError):
            ops.maximum(np.ones(3), 0.)

    def test_numpy_gives_them(self):
        ops = NumpyOps()
        a = np.array([1., -4., 9.])
        np.testing.assert_allclose(ops.sqrt(ops.abs(a)), [1., 2., 3.])
        self.assertEqual(ops.sum(a), 6.)
        self.assertEqual(ops.median(a), 1.)
        np.testing.assert_allclose(ops.maximum(a, 0.), [1., 0., 9.])
        np.testing.assert_allclose(ops.log1p(np.zeros(2)), [0., 0.])
        self.assertEqual(ops.stack([a, a]).shape, (3, 2))
        self.assertEqual(ops.wide(a.astype(np.float32)).dtype, np.float64)
        self.assertEqual(ops.to_host(a.astype(np.float32)).dtype, np.float64)


class TestMatchedScale(unittest.TestCase):

    def test_the_scale_follows_the_spread(self):
        residuals = np.random.default_rng(1).normal(0., 3., 100000)
        scale = matched_scale(residuals, OPS, 1.5, 0.01)
        self.assertAlmostEqual(scale, 4.5, delta=0.1)

    def test_data_without_noise_have_the_smallest_spread(self):
        self.assertAlmostEqual(matched_scale(np.zeros(10), OPS, 1.5, 0.01),
                               0.015)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
