'''Follow a rod-like cell through a sequence of holograms.

The shape of a cell (radius, length and index) does not change along its
trajectory; only its position and orientation do.  One hologram constrains
the shape only up to a valley in which the three compensate one another, but
the valley is different for each orientation, so several frames fix it.

1. :class:`~pylorenzmie.analysis.CapsuleEstimator.CapsuleEstimator` fits the
   first frame: the pose and a starting shape.
2. :meth:`CapsuleTracker.joint_shape` alternates (i) the pose of each of
   several frames at the current shape and (ii) the shape from the pixels of
   all of them at their poses.
3. :meth:`CapsuleTracker.track`, or :meth:`CapsuleTracker.follow` for whole
   images in which the cell moves farther, fits the pose of every frame at
   the fixed shape, each from the pose of the previous frame, and then
   tries the opposite tilt, because a cell that turns between frames can
   lead a fit to the wrong one.  No T-matrix is built after the first, so
   a frame of 130 x 130 pixels takes about 0.6 s.

Notes
-----
Fitting each frame of a video with the model and starting it from the fit of
the previous frame is the tracking of reference 1.  Wang, Garmann and
Manoharan followed *E. coli* through runs and tumbles that way, fitting the
index, the radius and the length in every frame (reference 2).  Holding the
shape of a cell fixed along its trajectory, and fitting it to several frames
at once, are developed for this package; we know of no published description
of them.

References
----------
1. S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang, A. van
   Blaaderen, P. van Oostrum and D. G. Grier, "Characterizing and tracking
   single colloidal particles with video holographic microscopy," *Optics
   Express* **15**, 18275-18282 (2007).
2. A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking E. coli runs and
   tumbles with scattering solutions and digital holographic microscopy,"
   *Optics Express* **24**, 23719-23725 (2016).
3. F. C. Cheong, C. C. Wong, Y. Gao, M. H. Nai, Y. Cui, S. Park, L. J.
   Kenney and C. T. Lim, "Rapid, high-throughput tracking of bacterial
   motility in 3D via phase-contrast holographic video microscopy,"
   *Biophysical Journal* **108**, 1248-1256 (2015).
   Tracking of bacteria in three dimensions by holographic microscopy.
4. S. A. Matthews et al., "Real-time 3D tracking of swimming microbes
   using digital holographic microscopy and deep learning," *PLoS ONE*
   **19**, e0301182 (2024).
   Tracking of swimming microbes with a neural network that detects them.
'''

from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator, Sequence
import logging
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from pylorenzmie.analysis.CapsuleEstimator import (POSE,
                                                   SHAPE,
                                                   nearer,
                                                   number,
                                                   subset_optimizer)
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.lib.lmtypes import Image
from pylorenzmie.theory import Instrument
from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
    AberratedTMatrixLorenzMie)
from pylorenzmie.theory.Sphere import ModelDomainError
from pylorenzmie.theory.Spherocylinder import canonical

logger = logging.getLogger(__name__)

#: Scale of the variables of the shape in the joint fit (μm, μm and none),
#: and the steps of the finite differences (the model's ``diff_steps``).
_SCALE = np.array([0.05, 0.3, 0.01])
_STEPS = np.array([1e-4, 1e-3, 1e-5])


@dataclass
class TrackedFrame:
    '''The pose of a cell in one frame.

    Attributes
    ----------
    pose : dict
        ``x_p``, ``y_p``, ``z_p``, ``theta`` and ``phi``, the angles in
        canonical form.
    redchi : float
        Reduced chi-squared of the frame.
    chi2 : float
        Chi-squared of the frame.
    dchi2 : float
        Evidence for the sign of the tilt: chi-squared of the best fit with
        the opposite tilt, minus that of this one.  Only :meth:`track
        <CapsuleTracker.track>` finds it; NaN otherwise.  About 20 is
        significant for noise that is independent from pixel to pixel.
    '''

    pose: dict
    redchi: float
    chi2: float = np.nan
    dchi2: float = np.nan


def _inside(image: Image, pose: dict) -> bool:
    '''Whether the center of a cell is in the image.'''
    ny, nx = image.shape
    return 0. <= pose['x_p'] <= nx - 1. and 0. <= pose['y_p'] <= ny - 1.


def region(image: Image, pose: dict, radius: int) -> Hologram:
    '''The part of an image that is around a cell.

    Parameters
    ----------
    image : numpy.ndarray
        A normalized image.
    pose : dict
        ``x_p`` and ``y_p`` of the cell, in pixels.
    radius : int
        Half the side of the region, in pixels.

    Returns
    -------
    hologram : Hologram
        The pixels, with their coordinates in the image.
    '''
    x, y = round(pose['x_p']), round(pose['y_p'])
    x0, y0 = max(x - radius, 0), max(y - radius, 0)
    return Hologram(image[y0:y + radius + 1, x0:x + radius + 1],
                    corner=(x0, y0))


@dataclass
class CapsuleTracker:
    '''Track a cell of known shape, and refine its shape from the frames.

    Parameters
    ----------
    instrument : Instrument
        The microscope.
    shape : dict
        ``a_p``, ``l_p`` and ``n_p`` of the cell, in μm and none.
    fraction : float, optional
        Fraction of the pixels that :meth:`track` fits.  With fewer pixels
        a frame is fitted faster and its pose is less certain.  Default: 1.
    spherical : float, optional
        Spherical aberration of the microscope, in wavelengths (see
        :func:`~pylorenzmie.theory.Aberrated.Aberrated`), which is held
        fixed.  Default: 0.
    check : callable, optional
        Called often by :meth:`joint_shape`: it can raise an exception to
        stop the fit.  Default: none.

    Attributes
    ----------
    nmax : int or None
        Number of partial waves, chosen for the shape.
    '''

    instrument: Instrument
    shape: dict
    fraction: float = 1.
    spherical: float = 0.
    check: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        self.nmax: int | None = None

    def _model(self,
               hologram: Hologram,
               pose: dict) -> Any:
        '''A calculator for a frame, at the shape of the tracker.'''
        model = AberratedTMatrixLorenzMie(
            coordinates=hologram.flat_coordinates,
            instrument=self.instrument,
            spherical=self.spherical)
        model.properties = {**pose, **self.shape}
        if self.nmax is None:
            self.nmax = model.fix_order()
        model.fixed_nmax = self.nmax
        return model

    def score(self,
              image: Image,
              pose: dict,
              radius: int = 60) -> float:
        '''Reduced chi-squared of a pose in an image, without a fit.

        Parameters
        ----------
        image : numpy.ndarray
            A normalized image.  Pixels that are not finite are left out.
        pose : dict
            ``x_p``, ``y_p``, ``z_p``, ``theta`` and ``phi``.
        radius : int, optional
            Half the side of the region that is compared, in pixels.
            Default: 60.

        Returns
        -------
        redchi : float
        '''
        pose = {name: pose[name] for name in POSE}
        hologram = region(image, pose, radius)
        good = ~hologram.excluded.ravel()
        model = self._model(hologram, pose)
        rest = (model.hologram() - hologram.flat_data)[good]
        return float(np.sum((rest / self.instrument.noise)**2)
                     / (rest.size - len(POSE)))

    @staticmethod
    def _fit(model: Any,
             hologram: Hologram,
             start: dict,
             shape: dict,
             fraction: float,
             free: Sequence[str] = POSE) -> TrackedFrame:
        '''Fit the pose of one frame at the shape of the model.'''
        model.properties = {**start, **shape}
        optimizer = subset_optimizer(model,
                                     free,
                                     np.array(hologram.excluded, dtype=bool),
                                     fraction)
        fit = optimizer.optimize(hologram)
        pose = {k: number(model.properties[k]) for k in POSE}
        pose['theta'], pose['phi'] = canonical(pose['theta'], pose['phi'])
        redchi = number(fit['redchi'])
        chi2 = redchi * (number(fit['npix']) - len(free))
        return TrackedFrame(pose=pose, redchi=redchi, chi2=chi2)

    def _challenge(self,
                   model: Any,
                   hologram: Hologram,
                   frame: TrackedFrame) -> TrackedFrame:
        '''The better of a fit and the one with the opposite tilt.

        The opposite tilt is held while the rest of the pose adapts, and is
        then set free.  It may return to the first fit, and the evidence
        is then that of the tilt that was held.
        '''
        opposite = {**frame.pose, 'theta': -frame.pose['theta']}
        held = self._fit(model,
                         hologram,
                         opposite,
                         self.shape,
                         self.fraction,
                         [name for name in POSE if name != 'theta'])
        other = self._fit(model,
                          hologram,
                          held.pose,
                          self.shape,
                          self.fraction)
        if nearer(other.pose, frame.pose, held.pose):
            other = held                # it has returned to the first fit
        if other.chi2 < frame.chi2:
            frame, other = other, frame
        frame.dchi2 = other.chi2 - frame.chi2
        return frame

    def track(self,
              images: Sequence[Image],
              start: dict) -> list[TrackedFrame]:
        '''Fit the pose of every frame at the fixed shape.

        Each frame starts from the pose of the previous one, and the opposite
        tilt is tried too.

        Parameters
        ----------
        images : sequence of numpy.ndarray
            Normalized holograms of the cell, cropped about it.
        start : dict
            Pose in the first frame (``x_p``, ``y_p``, ``z_p``, ``theta``,
            ``phi``).

        Returns
        -------
        frames : list of TrackedFrame
            The fitted pose of each frame, the angles in canonical form, and
            the evidence for the sign of its tilt.
        '''
        frames: list[TrackedFrame] = []
        pose = {k: start[k] for k in POSE}
        model = None
        for image in images:
            hologram = Hologram(image)
            if model is None:
                model = self._model(hologram, pose)
            fraction = self.fraction
            frame = self._fit(model, hologram, pose, self.shape, fraction)
            frame = self._challenge(model, hologram, frame)
            pose = frame.pose
            frames.append(frame)
        return frames

    def follow(self,
               images: Iterable[Image],
               start: dict,
               radius: int = 60,
               reach: int = 20) -> Iterator[TrackedFrame]:
        '''Follow a cell through images that are larger than its hologram.

        The region that is fitted moves with the cell.  In each image after
        the first, the cell is looked for near the place that its last step
        leads to, where the hologram of its last pose matches the image best,
        and its pose is then fitted as by :meth:`track`.

        Parameters
        ----------
        images : iterable of numpy.ndarray
            Normalized images, all of one shape, read one at a time.
            Pixels that are not finite are left out.
        start : dict
            Pose in the first image, in the coordinates of the image.
        radius : int, optional
            Half the side of the region that is fitted, in pixels.
            Default: 60.
        reach : int, optional
            How far the cell can be from the place where it is expected, in
            pixels along x and y.  Default: 20.

        Yields
        ------
        frame : TrackedFrame
            The pose in each image, in the coordinates of the image.  It ends
            when the cell leaves the image, or with the images.
        '''
        pose = {k: number(start[k]) for k in POSE}
        step = np.zeros(2)
        model = None
        for image in images:
            guess = {**pose,
                     'x_p': pose['x_p'] + step[0],
                     'y_p': pose['y_p'] + step[1]}
            if not _inside(image, guess):
                return
            if model is None:
                model = self._model(region(image, guess, radius), guess)
            else:
                guess = self._locate(model, image, guess, radius, reach)
            if not _inside(image, guess):
                return
            hologram = region(image, guess, radius)
            frame = self._fit(model,
                              hologram,
                              guess,
                              self.shape,
                              self.fraction)
            frame = self._challenge(model, hologram, frame)
            if not _inside(image, frame.pose):
                return
            step = np.array([frame.pose[k] - pose[k] for k in ('x_p', 'y_p')])
            pose = frame.pose
            yield frame

    def _locate(self,
                model: Any,
                image: Image,
                guess: dict,
                radius: int,
                reach: int) -> dict:
        '''Move a pose to where its hologram matches the image best.'''
        x, y = round(guess['x_p']), round(guess['y_p'])
        size = 2 * radius + 1
        model.coordinates = model.meshgrid((size, size),
                                           corner=(x - radius, y - radius))
        model.properties = {**guess, **self.shape}
        pattern = model.hologram().reshape(size, size)
        pattern = pattern - np.mean(pattern)
        # the image around the region, and nothing where there is no image
        wide = radius + reach
        ny, nx = image.shape
        found = np.zeros((2 * wide + 1, 2 * wide + 1))
        rows = slice(max(y - wide, 0), min(y + wide + 1, ny))
        columns = slice(max(x - wide, 0), min(x + wide + 1, nx))
        part = np.asarray(image[rows, columns], dtype=float) - 1.
        found[rows.start - y + wide:rows.stop - y + wide,
              columns.start - x + wide:columns.stop - x + wide] = (
                  np.where(np.isfinite(part), part, 0.))
        match = fftconvolve(found, pattern[::-1, ::-1], mode='valid')
        row, column = np.unravel_index(int(np.argmax(match)), match.shape)
        return {**guess,
                'x_p': guess['x_p'] + float(column) - reach,
                'y_p': guess['y_p'] + float(row) - reach}

    def joint_shape(self,
                    images: Sequence[Image | Hologram],
                    poses: Sequence[dict],
                    iterations: int = 3,
                    free: Sequence[str] = SHAPE
                    ) -> tuple[dict, list[TrackedFrame], float]:
        '''Fit the shape to all of the frames at once.

        Alternates the pose of each frame with the shape from the pixels of
        all frames.  The tracker's :attr:`shape` is set to the result.

        Parameters
        ----------
        images : sequence of numpy.ndarray or Hologram
            Normalized holograms of the cell, cropped about it.  Five frames
            with a range of orientations fix the shape much better than one.
            A :class:`~pylorenzmie.analysis.Hologram.Hologram` has the
            coordinates of its region.  Pixels that are not finite are left
            out.
        poses : sequence of dict
            Starting pose of each frame.
        iterations : int
            Number of passes. Default: 3.
        free : sequence of str, optional
            Parameters of the shape that are fitted; the others keep their
            values.  Default: all three.

        Returns
        -------
        shape : dict
            ``a_p``, ``l_p`` and ``n_p``.
        frames : list of TrackedFrame
            The pose of each frame at that shape.
        redchi : float
            Reduced chi-squared of all of the frames together.
        '''
        holograms = [image if isinstance(image, Hologram) else Hologram(image)
                     for image in images]
        free = [name for name in SHAPE if name in free]
        if not free:
            raise ValueError('there is no parameter of the shape to fit')
        which = [SHAPE.index(name) for name in free]
        check = self.check or (lambda: None)
        frames = [TrackedFrame(pose={k: p[k] for k in POSE}, redchi=np.nan)
                  for p in poses]
        data = [h.flat_data for h in holograms]
        good = [~h.excluded.ravel() for h in holograms]
        shape = dict(self.shape)
        sigma = self.instrument.noise
        model = self._model(holograms[0], frames[0].pose)
        redchi = np.nan
        for _ in range(iterations):
            for i, hologram in enumerate(holograms):
                check()
                pose = frames[i].pose
                frames[i] = self._fit(model, hologram, pose, shape, 1.)

            def residuals(values: np.ndarray) -> np.ndarray:
                model.properties = {**shape,
                                    **dict(zip(free, values, strict=True))}
                out = []
                for i, hologram in enumerate(holograms):
                    check()
                    model.coordinates = hologram.flat_coordinates
                    model.properties = frames[i].pose
                    difference = model.hologram() - data[i]
                    out.append(difference[good[i]] / sigma)
                return np.concatenate(out)

            start = np.array([shape[k] for k in free])
            try:
                fit = least_squares(residuals,
                                    start,
                                    method='lm',
                                    x_scale=_SCALE[which],
                                    diff_step=_STEPS[which] / start)
            except ModelDomainError:
                break
            shape.update(zip(free, map(float, fit.x), strict=True))
            dof = fit.fun.size - len(free) - len(POSE) * len(frames)
            redchi = float(np.sum(fit.fun**2) / dof)
            logger.debug('joint shape: %s redchi %.4f', shape, redchi)
        self.shape = shape
        return shape, frames, redchi
