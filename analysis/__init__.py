from contextlib import suppress
from typing import Any
import warnings
from .Localizer import Localizer
from .CellLocalizer import CellLocalizer
from .BaseEstimator import BaseEstimator
from .Estimator import Estimator
from .DEEstimator import DEEstimator
from .PairEstimator import PairEstimator
from .RadialEstimator import RadialEstimator
from .CATCHAnalyzer import CATCHAnalyzer, catch_available
from .Optimizer import Optimizer
from .RadialOptimizer import RadialOptimizer
from .Mask import Mask
from .RadialMask import RadialMask
from .Feature import Feature
from .Frame import Frame
from .Trajectory import Trajectory
from .FastCapsuleEstimator import FastCapsuleEstimator
from .CellAnalyzer import CellAnalyzer
from .Hologram import Hologram
from .MotionBlur import MotionBlur
from .pair_grouping import group_overlapping

__all__ = ['Hologram', 'Localizer', 'CellLocalizer',
           'BaseEstimator', 'Estimator',
           'DEEstimator', 'PairEstimator', 'RadialEstimator',
           'CATCHAnalyzer', 'catch_available',
           'Optimizer', 'RadialOptimizer', 'Mask', 'RadialMask', 'Feature',
           'Frame', 'Trajectory', 'group_overlapping',
           'FastCapsuleEstimator', 'CellAnalyzer', 'MotionBlur']

# What needs an optional library is a name of the package only if the library
# is installed: ``from pylorenzmie.analysis import *`` fails for a name in
# __all__ that the package does not have.
with suppress(ImportError):
    from .MLPEstimator import MLPEstimator
    __all__ += ['MLPEstimator']
with suppress(ImportError):      # they need Numba
    from .CapsuleEstimator import CapsuleEstimator
    from .CapsuleTracker import CapsuleTracker
    __all__ += ['CapsuleEstimator', 'CapsuleTracker']
with suppress(ImportError):
    from .cupyOptimizer import cupyOptimizer
    __all__ += ['cupyOptimizer']


def __getattr__(name: str) -> Any:
    '''The old name of a class, with a warning.'''
    if name == 'CellTracker':
        warnings.warn('CellTracker is now CellAnalyzer, and the old name '
                      'will be removed',
                      DeprecationWarning,
                      stacklevel=2)
        return CellAnalyzer
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
