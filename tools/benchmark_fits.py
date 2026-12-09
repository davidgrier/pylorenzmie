'''Time the fit of one sphere on the processor and on a GPU.

For each image size and each backend that works on this machine, the script
fits a simulated hologram of a sphere (noise 0.02, a start a percent or so
from the truth) with the solver of scipy and, on a GPU backend, with the
solver that runs on the GPU (``settings['method'] = 'device'``), by least
squares and with the robust Cauchy loss.  It prints the median time of a fit,
how much faster each fit is than the fit of the processor, and how well the
fit agrees with the one of the processor: the largest difference of a
parameter in units of its uncertainty, and the largest difference of an
uncertainty in percent.

The times depend on the hardware and on the versions of the libraries, which
the script prints first.  A fit that does not end near the truth (a sphere of
2 to 3 um from a start that is off by a percent can end in a local minimum)
is timed all the same, but its agreement is meaningless: look at the
differences, not only at the times.

Usage: python tools/benchmark_fits.py [--sizes 100 201 512 1024]
       [--backends cpu cupy torch] [--radius 1.0] [--repeats 5]
'''

from __future__ import annotations

import argparse
import platform
import time
import warnings
from collections.abc import Mapping, Sequence
from importlib import metadata
from typing import Any, NamedTuple

import numpy as np

from pylorenzmie.analysis import Mask, Optimizer
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.theory import Instrument, LorenzMie, Sphere

NOISE = 0.02
BACKENDS = ('cpu', 'cupy', 'torch')
SIZES = (100, 201, 512, 1024)       # pixels on a side

SETTINGS = {
    'scipy': {'least squares': dict(method='lm'),
              'robust': dict(method='trf',
                             loss='cauchy',
                             f_scale='auto')},
    'device': {'least squares': dict(method='device'),
               'robust': dict(method='device',
                              loss='cauchy',
                              f_scale='auto')}}
MODES = ('least squares', 'robust')


class Row(NamedTuple):
    '''One line of the table: a backend and a solver at one size.'''

    backend: str
    solver: str
    pixels: int
    ms: dict[str, float]
    speedup: dict[str, float]
    shift: float                # of a parameter from the processor's, sigma
    spread: float               # of an uncertainty from the processor's, %


def calculator(backend: str) -> Any:
    '''The calculator of a backend, or None if it does not work here.

    Parameters
    ----------
    backend : str
        ``'cpu'`` (the default calculator), ``'cupy'`` or ``'torch'``.

    Returns
    -------
    cls : type or None
        The class, if a hologram of a small sphere can be computed with it.
    '''
    try:
        if backend == 'cupy':
            from pylorenzmie.theory.cupyLorenzMie import cupyLorenzMie
            cls: Any = cupyLorenzMie
        elif backend == 'torch':
            from pylorenzmie.theory.torchLorenzMie import torchLorenzMie
            cls = torchLorenzMie
        else:
            cls = LorenzMie
        model = cls()
        model.coordinates = model.meshgrid((8, 8))
        model.particle = Sphere(x_p=4., y_p=4., z_p=100., a_p=1., n_p=1.5)
        model.hologram()
    except Exception:       # a missing library, or no GPU: skip the backend
        return None
    return cls


def simulate(n: int,
             radius: float = 1.,
             seed: int = 5) -> tuple[Hologram, dict[str, float]]:
    '''A noisy hologram of a sphere, and a start for its fit.

    Parameters
    ----------
    n : int
        Pixels on a side.
    radius : float, optional
        Radius of the sphere [um].  Default: 1.
    seed : int, optional
        Seed of the noise.  Default: 5.

    Returns
    -------
    hologram : Hologram
        The image, of ``n`` by ``n`` pixels.
    start : dict
        Properties of a sphere near the one that made the image: the height
        and the radius a percent too large, the index a percent too small
        and ``x_p`` off by 0.4 pixel.
    '''
    rng = np.random.default_rng(seed)
    truth = dict(a_p=radius, n_p=1.59, x_p=n / 2, y_p=n / 2, z_p=300.)
    model = LorenzMie(instrument=Instrument(noise=NOISE))
    model.coordinates = model.meshgrid((n, n))
    model.particle = Sphere(**truth)
    image = model.hologram() + NOISE * rng.standard_normal(n * n)
    start = dict(truth,
                 z_p=1.01 * truth['z_p'],
                 a_p=1.01 * truth['a_p'],
                 n_p=0.99 * truth['n_p'],
                 x_p=truth['x_p'] + 0.4)
    return Hologram(image.reshape(n, n)), start


def fit(cls: Any,
        hologram: Hologram,
        start: dict[str, float],
        settings: Mapping[str, Any],
        repeats: int = 5) -> tuple[float, Any]:
    '''Median time of a fit [ms], and the result of the last one.

    Parameters
    ----------
    cls : type
        Calculator.  :meth:`Optimizer.for_model` gives the optimizer.
    hologram : Hologram
        Image to fit.
    start : dict
        Starting properties of the sphere.
    settings : dict
        Settings of the optimizer.
    repeats : int, optional
        Number of timed fits, after one that is not timed.  Default: 5.

    Returns
    -------
    ms : float
        Median time of one fit, in milliseconds.
    result : pandas.Series
        What the last fit returned.
    '''
    model = cls(instrument=Instrument(noise=NOISE))
    optimizer = Optimizer.for_model(model, mask=Mask(fraction=1.))
    optimizer.settings.update(settings)
    times = []
    result = None
    for _ in range(repeats + 1):
        model.particle = Sphere(**start)
        began = time.perf_counter()
        result = optimizer.optimize(hologram)
        times.append(time.perf_counter() - began)
    return 1e3 * float(np.median(times[1:])), result


def agreement(result: Mapping[str, float],
              reference: Mapping[str, float],
              names: Sequence[str]) -> tuple[float, float]:
    '''How far a fit is from a reference fit.

    Parameters
    ----------
    result, reference : pandas.Series
        Fits, with the uncertainty ``d`` + name of each parameter.
    names : sequence of str
        The parameters that were fitted.

    Returns
    -------
    shift : float
        Largest difference of a parameter, in the uncertainty of the
        reference.
    spread : float
        Largest difference of an uncertainty, in percent.
    '''
    shift = max(abs(result[p] - reference[p]) / reference['d' + p]
                for p in names)
    spread = max(abs(result['d' + p] / reference['d' + p] - 1.)
                 for p in names)
    return float(shift), 100. * float(spread)


def benchmark(sizes: Sequence[int] = SIZES,
              backends: Sequence[str] = BACKENDS,
              radius: float = 1.,
              repeats: int = 5) -> list[Row]:
    '''Fit a sphere at each size with each backend and solver.

    Parameters
    ----------
    sizes : sequence of int, optional
        Pixels on a side of each image.  Default: 100, 201, 512, 1024.
    backends : sequence of str, optional
        Any of ``'cpu'``, ``'cupy'`` and ``'torch'``; one that does not work
        on this machine is left out.  ``'cpu'`` is the reference for the
        speedups and the agreement, and is fitted whether it is named or not.
        Default: all three.
    radius : float, optional
        Radius of the sphere [um].  Default: 1.
    repeats : int, optional
        Fits that are timed at each size.  Default: 5.

    Returns
    -------
    rows : list of Row
        The table, in the order of sizes, backends and solvers.
    '''
    classes: dict[str, Any] = {}
    for name in ('cpu', *[b for b in backends if b != 'cpu']):
        cls = calculator(name)
        if cls is not None:
            classes[name] = cls
    rows = []
    for n in sizes:
        hologram, start = simulate(n, radius)
        reference: dict[str, Any] = {}
        for name, cls in classes.items():
            for solver in ('scipy', 'device'):
                if solver == 'device' and name == 'cpu':
                    continue
                ms: dict[str, float] = {}
                results: dict[str, Any] = {}
                for mode in MODES:
                    ms[mode], results[mode] = fit(cls,
                                                  hologram,
                                                  start,
                                                  SETTINGS[solver][mode],
                                                  repeats)
                if name == 'cpu':
                    reference = dict(ms=ms, results=results)
                names = ('x_p', 'y_p', 'z_p', 'a_p', 'n_p')
                agree = [agreement(results[mode],
                                   reference['results'][mode],
                                   names) for mode in MODES]
                rows.append(Row(
                    backend=name,
                    solver=solver,
                    pixels=n * n,
                    ms=ms,
                    speedup={m: reference['ms'][m] / ms[m] for m in MODES},
                    shift=max(a[0] for a in agree),
                    spread=max(a[1] for a in agree)))
    return rows


def versions() -> str:
    '''Describe the machine and the libraries, for the head of the table.'''
    lines = [f'{platform.platform()}, Python {platform.python_version()}']
    wheels = {'cupy': ('cupy', 'cupy-cuda12x', 'cupy-cuda13x', 'cupy-cuda11x')}
    for package in ('numpy', 'scipy', 'numba', 'torch', 'cupy', 'pylorenzmie'):
        version = '-'
        for wheel in wheels.get(package, (package,)):
            try:
                version = metadata.version(wheel)
                break
            except metadata.PackageNotFoundError:
                continue
        lines.append(f'{package} {version}')
    return ', '.join(lines)


def table(rows: Sequence[Row]) -> str:
    '''Format the rows as text.

    Parameters
    ----------
    rows : sequence of Row
        What :func:`benchmark` returns.

    Returns
    -------
    text : str
        One line per row: times in milliseconds for least squares and for
        the robust loss, the speedups over the processor, and the agreement
        with it.
    '''
    head = ('backend solver    pixels   least squares   robust'
            '     speedup (ls | robust)   shift   spread')
    lines = [head, '-' * len(head)]
    lines.extend(
        f'{row.backend:7s} {row.solver:7s} {row.pixels:8d}'
        f'   {row.ms["least squares"]:10.0f} ms'
        f'  {row.ms["robust"]:6.0f} ms'
        f'   {row.speedup["least squares"]:9.1f}x'
        f' | {row.speedup["robust"]:5.1f}x'
        f'   {row.shift:5.2f}s  {row.spread:5.2f}%'
        for row in rows)
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    '''Run the benchmark and print the table.'''
    summary = (__doc__ or '').split('\n')[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument('--sizes',
                        type=int,
                        nargs='+',
                        default=list(SIZES),
                        help='pixels on a side of each image')
    parser.add_argument('--backends',
                        nargs='+',
                        choices=BACKENDS,
                        default=list(BACKENDS),
                        help='backends to time; cpu is always the reference')
    parser.add_argument('--radius',
                        type=float,
                        default=1.,
                        help='radius of the sphere [um]')
    parser.add_argument('--repeats',
                        type=int,
                        default=5,
                        help='timed fits at each size')
    args = parser.parse_args(argv)
    warnings.filterwarnings('ignore')
    print(versions())
    print(table(benchmark(args.sizes,
                          args.backends,
                          args.radius,
                          args.repeats)))


if __name__ == '__main__':  # pragma: no cover
    main()
