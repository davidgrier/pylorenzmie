'''The calculator for a rod-like cell with the aberrations of the microscope.

:class:`AberratedTMatrixLorenzMie` is
:func:`~pylorenzmie.theory.Aberrated.Aberrated` applied to
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie`.  Like that
calculator it needs Numba, and is imported from its module.
'''

from pylorenzmie.theory.Aberrated import Aberrated
from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie

AberratedTMatrixLorenzMie = Aberrated(TMatrixLorenzMie)
# pickle finds a class by its name in its module
AberratedTMatrixLorenzMie.__module__ = __name__
AberratedTMatrixLorenzMie.__qualname__ = 'AberratedTMatrixLorenzMie'
AberratedTMatrixLorenzMie.__name__ = 'AberratedTMatrixLorenzMie'
AberratedTMatrixLorenzMie.__doc__ = '''A rod-like cell, seen with aberrations.

Inherits from
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie`, and has the
parameters ``defocus``, ``spherical``, ``coma``, ``astigmatism``,
``distortion``, ``piston``, ``x_c`` and ``y_c`` of
:func:`~pylorenzmie.theory.Aberrated.Aberrated`, which describes them.
All are 0 by default.
'''
