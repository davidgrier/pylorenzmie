import unittest
import pandas as pd
import numpy as np

from pylorenzmie.analysis import (BaseEstimator, DEEstimator, Estimator,
                                  Hologram, RadialEstimator)
from pylorenzmie.lib.lmtypes import Result
from pylorenzmie.theory import Instrument, LorenzMie


class _ConcreteEstimator(BaseEstimator):
    '''Minimal concrete subclass for testing.'''

    @BaseEstimator.properties.getter
    def properties(self):
        return dict()

    def estimate(self, hologram: Hologram) -> Result:
        return pd.Series({'x_p': 0., 'y_p': 0.})


class TestBaseEstimator(unittest.TestCase):

    def test_cannot_instantiate_abstract(self):
        '''BaseEstimator cannot be instantiated directly.'''
        with self.assertRaises(TypeError):
            BaseEstimator()

    def test_concrete_subclass_instantiates(self):
        '''A subclass implementing estimate and properties can be instantiated.'''
        est = _ConcreteEstimator()
        self.assertIsInstance(est, BaseEstimator)

    def test_estimate_returns_series(self):
        '''estimate returns a pandas.Series.'''
        est = _ConcreteEstimator()
        hologram = Hologram(np.random.rand(50, 50))
        result = est.estimate(hologram)
        self.assertIsInstance(result, pd.Series)

    def test_missing_estimate_raises(self):
        '''Subclass without estimate cannot be instantiated.'''
        class _NoEstimate(BaseEstimator):
            @BaseEstimator.properties.getter
            def properties(self):
                return dict()

        with self.assertRaises(TypeError):
            _NoEstimate()

    def test_missing_properties_raises(self):
        '''Subclass without properties cannot be instantiated.'''
        class _NoProperties(BaseEstimator):
            def estimate(self, hologram):
                return pd.Series()

        with self.assertRaises(TypeError):
            _NoProperties()

    def test_estimators_can_be_compared(self):
        some = np.zeros((4, 5), dtype=bool)
        other = some.copy()
        other[1, 2] = True

        def settings(exclude=None, center=None):
            result = [_ConcreteEstimator(),
                      Estimator(instrument=Instrument()),
                      DEEstimator(model=LorenzMie()),
                      RadialEstimator(model=LorenzMie())]
            for estimator in result:
                estimator.exclude = exclude
                estimator.center = center
            return result

        for a, same, *different in zip(settings(some),
                                       settings(some.copy()),
                                       settings(other),
                                       settings(),
                                       settings(some, (1., 2.)),
                                       strict=True):
            with self.subTest(type(a).__name__):
                self.assertEqual(a, same)
                for b in different:
                    self.assertNotEqual(a, b)
        self.assertNotEqual(settings()[1], settings()[2])
        self.assertNotEqual(DEEstimator(model=LorenzMie(), seed=1),
                            DEEstimator(model=LorenzMie()))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
