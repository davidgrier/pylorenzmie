from pathlib import Path

from pylorenzmie.ecolitool.parameters import PARAMETERS
from pylorenzmie.lmtool.LMWidget import LMWidget
from pylorenzmie.lmtool.ParameterWidget import ParameterWidget
from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
    AberratedTMatrixLorenzMie)


class EColiWidget(LMWidget):
    '''Parameter-control panel for the model of a rod-like cell.

    The shape of the cell is its radius ``a_p``, the straight length
    ``l_p`` of its cylinder and its index ``n_p``, and its orientation is
    the inclination ``theta`` of its axis from the imaging plane and the
    azimuth ``phi`` of the axis from the x axis of the camera, in radians.
    ``spherical`` is the spherical aberration of the microscope.  The model
    is an
    :class:`~pylorenzmie.theory.AberratedTMatrixLorenzMie.AberratedTMatrixLorenzMie`.
    '''

    cls = AberratedTMatrixLorenzMie
    uiFile = str(Path(__file__).parent / 'EColiWidget.ui')
    specs = PARAMETERS

    # the controls that EColiWidget.ui adds to those of LMWidget
    l_p: ParameterWidget
    theta: ParameterWidget
    phi: ParameterWidget
    noise: ParameterWidget
    spherical: ParameterWidget


if __name__ == '__main__':  # pragma: no cover
    EColiWidget.example()
