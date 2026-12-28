'''Steps of the finite differences of a hologram in single precision.'''

from collections.abc import Mapping
from types import MappingProxyType

# Chosen with the Metal kernel against double precision for spheres of 0.3 to
# 3 um at heights of 50 to 700 pixels (positions in pixels, radii in um).
# The steps of the radius, the index and the instrument are those that give
# the most accurate derivative; fits converged better with steps of the
# position five times the most accurate ones.  The CUDA kernels have the same
# errors: with these steps the Jacobian of a sphere of 0.5 to 3 um differs
# from one in double precision by 0.1% to 0.8%.
SINGLE_PRECISION_STEPS: Mapping[str, float] = MappingProxyType({
    'x_p': 5e-2, 'y_p': 5e-2, 'z_p': 0.15,
    'a_p': 1e-4, 'n_p': 3e-5, 'k_p': 3e-5,
    't_s': 1e-4, 'n_s': 3e-5, 'k_s': 3e-5,
    'wavelength': 1e-5, 'magnification': 1e-6, 'n_m': 1e-4,
    'defocus': 1e-3, 'spherical': 1e-3, 'coma': 1e-4,
    'astigmatism': 1e-5, 'distortion': 1e-6, 'piston': 1e-4,
    'x_c': 3e-3, 'y_c': 3e-3, 'polarization': 3e-2})
