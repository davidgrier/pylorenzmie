'''The parameters that ecolitool shows, and how.

The optics, the position and the absorption are those of lmtool; the shape
and the orientation of the cell are new.  See
:mod:`pylorenzmie.lmtool.parameters` for what a specification says.
'''

from pylorenzmie.lmtool.parameters import ParameterSpec, specification

#: The parameters of the model, in the order of the panel.
PARAMETERS = (
    specification('wavelength'),
    specification('magnification'),
    specification('n_m'),
    ParameterSpec(
        name='a_p',
        text='a<sub>p</sub>',
        range=(0.2, 0.9),
        value=0.5,
        decimals=3,
        step=0.005,
        suffix=' μm'),
    ParameterSpec(
        name='l_p',
        text='l<sub>p</sub>',
        range=(0.0, 3.0),
        value=2.0,
        decimals=3,
        step=0.02,
        suffix=' μm'),
    ParameterSpec(
        name='n_p',
        text='n<sub>p</sub>',
        range=(1.3, 1.5),
        value=1.38,
        decimals=4,
        step=0.001),
    specification('k_p'),
    specification('x_p'),
    specification('y_p'),
    ParameterSpec(          # negative below the focal plane
        name='z_p',
        text='z<sub>p</sub>',
        range=(-2000.0, 2000.0),
        value=100.0,
        decimals=2,
        step=0.1,
        suffix=' pixel'),
    ParameterSpec(
        name='theta',
        text='θ',
        range=(-1.5708, 1.5708),
        value=0.0,
        decimals=3,
        step=0.01,
        suffix=' rad'),
    ParameterSpec(
        name='phi',
        text='φ',
        range=(-3.1416, 3.1416),
        value=0.0,
        decimals=3,
        step=0.01,
        suffix=' rad'),
    specification('noise'),
    specification('polarization'),
    ParameterSpec(          # finer than that of lmtool
        name='spherical',
        text='spherical',
        range=(-10.0, 10.0),
        value=0.0,
        decimals=2,
        step=0.05,
        fixed=True),
)
