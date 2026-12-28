import unittest
from unittest import mock

import numpy as np
import pandas as pd

from pylorenzmie.analysis import Hologram
from pylorenzmie.theory import Instrument, ModelDomainError
from pylorenzmie.theory.Spherocylinder import canonical, director

try:
    from pylorenzmie.analysis.CapsuleEstimator import (
        POSE, Candidate, CapsuleEstimator, capsule_radius, capsule_volume)
    from pylorenzmie.analysis.CapsuleTracker import CapsuleTracker
    from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
        AberratedTMatrixLorenzMie)
    from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
except ImportError:                                  # pragma: no cover
    CapsuleEstimator = None

SIZE = 51
NOISE = 0.02
TRUTH = {'x_p': 25.4, 'y_p': 24.3, 'z_p': 170., 'a_p': 0.5, 'l_p': 1.8,
         'n_p': 1.40, 'theta': 0.6, 'phi': 0.9}


def microscope():
    '''The instrument of the simulated holograms.'''
    return Instrument(wavelength=0.532,
                      magnification=0.1,
                      n_m=1.33,
                      noise=NOISE)


class TestCanonical(unittest.TestCase):

    def test_director_and_canonical(self):
        for theta, phi in ((0.3, 2.0), (-1.2, -2.5), (0.7, 0.1),
                           (-0.4, 3.0)):
            t, p = canonical(theta, phi)
            self.assertTrue(-np.pi / 2 <= t <= np.pi / 2)
            self.assertTrue(-np.pi / 2 < p <= np.pi / 2)
            self.assertTrue(np.allclose(abs(director(t, p)
                                            @ director(theta, phi)), 1.))

    def test_the_mirror_state_is_not_the_same_director(self):
        t, p = canonical(0.5, 0.4)
        mirror = canonical(-0.5, 0.4)
        self.assertAlmostEqual(mirror[0], -t)
        self.assertAlmostEqual(mirror[1], p)


@unittest.skipIf(CapsuleEstimator is None, 'numba is not available')
class TestCapsuleGeometry(unittest.TestCase):

    def test_radius_has_the_volume(self):
        for length in (0., 1., 2.5):
            a = capsule_radius(1.3, length)
            self.assertAlmostEqual(capsule_volume(a, length), 1.3)

    def test_no_radius_for_a_negative_volume(self):
        with self.assertRaises(ValueError):
            capsule_radius(-1., 1.)


@unittest.skipIf(CapsuleEstimator is None, 'numba is not available')
class TestCapsuleEstimator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.instrument = microscope()
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=cls.instrument)
        model.particle.properties = TRUTH
        noise = np.random.default_rng(1).normal(size=coordinates.shape[1])
        cls.image = (model.hologram() + NOISE * noise).reshape(SIZE, SIZE)
        model = TMatrixLorenzMie(instrument=cls.instrument)
        cls.estimator = CapsuleEstimator(model=model)
        cls.estimate = cls.estimator.estimate(Hologram(cls.image))

    def test_estimate_is_the_cell(self):
        for name, tolerance in (('x_p', 0.3), ('y_p', 0.3), ('z_p', 5.),
                                ('a_p', 0.03), ('l_p', 0.2), ('n_p', 0.01),
                                ('theta', 0.05), ('phi', 0.05)):
            value = self.estimate[name]
            self.assertAlmostEqual(value, TRUTH[name], delta=tolerance)

    def test_fit_is_at_the_noise_level(self):
        result = self.estimator.result
        self.assertIsNotNone(result)
        self.assertLess(result.best.redchi, 1.1)
        self.assertEqual(self.estimator.properties, result.best.params)

    def test_the_sign_of_the_tilt_is_determined(self):
        result = self.estimator.result
        self.assertGreater(result.dchi2, 20.)
        mirror = result.mirror.params['theta']
        best = result.best.params['theta']
        self.assertAlmostEqual(mirror, -best, delta=0.3)

    def test_a_fit_that_stopped_short_is_polished(self):
        hologram = Hologram(self.image)
        best = self.estimator.result.best
        # a state in the valley of the shape
        params = {**best.params, 'z_p': best.params['z_p'] + 2.}
        model = self.estimator._model(hologram, params)
        free = [name for name in (*POSE, 'a_p', 'l_p', 'n_p')
                if name != 'z_p']
        short = self.estimator._pose(model, hologram, free)
        short.params.update({name: float(model.properties[name])
                             for name in params})
        self.assertGreater(short.chi2, best.chi2 + 5.)
        found = self.estimator._polish(hologram, short)
        self.assertLess(found.chi2, best.chi2 + 1.)
        self.assertAlmostEqual(found.params['z_p'],
                               best.params['z_p'],
                               delta=0.2)

    def test_the_nudges_keep_the_polarizability(self):
        params = {**TRUTH, 'spherical': 1.}
        model = AberratedTMatrixLorenzMie(instrument=self.instrument)
        estimator = CapsuleEstimator(model=model, vary=('spherical',))
        places = estimator._nudges(params)
        self.assertEqual(len(places), 4)

        def excess(p):
            return (p['n_p'] - 1.33) * capsule_volume(p['a_p'], p['l_p'])

        for place in places:
            self.assertAlmostEqual(excess(place), excess(params))
        self.assertEqual([p['spherical'] for p in places],
                         [1., 1., 1.3, 0.7])
        self.assertEqual(len(self.estimator._nudges(TRUTH)), 2)

    def test_a_large_region_has_as_many_seed_pixels_as_a_small_one(self):
        used = []
        make = CapsuleEstimator._calculator

        def calculator(estimator, coordinates, *args, **kwargs):
            used.append(coordinates.shape[1])
            raise RuntimeError

        with mock.patch.object(CapsuleEstimator, '_calculator', calculator):
            for size in (80, 180):
                with self.assertRaises(RuntimeError):
                    self.estimator._seeds(Hologram(np.ones((size, size))),
                                          {},
                                          'prior')
        self.assertIs(CapsuleEstimator._calculator, make)
        self.assertEqual(used[0], 400)
        self.assertLess(used[1], 450)

    def test_the_steps_are_reported(self):
        steps = []
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=self.instrument),
            lengths=(2.,),
            progress=steps.append)
        estimator.estimate(Hologram(self.image))
        self.assertEqual(steps[:3], ['looking for the height',
                                     'trying orientations',
                                     'fit 1'])
        self.assertIn('testing the opposite tilt', steps)

    def test_a_small_tilt_has_evidence_too(self):
        # a fit from the mirror state returns to the tilt of the cell
        truth = {**TRUTH, 'z_p': -100., 'theta': 0.2}
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=self.instrument)
        model.particle.properties = truth
        noise = np.random.default_rng(1).normal(size=coordinates.shape[1])
        image = (model.hologram() + 0.25 * NOISE * noise)
        hologram = Hologram(image.reshape(SIZE, SIZE))
        instrument = Instrument(wavelength=0.532,
                                magnification=0.1,
                                n_m=1.33,
                                noise=0.25 * NOISE)
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=instrument))
        params = dict(truth)
        first = Candidate(sign=1, params=params)
        state = estimator._pose(estimator._model(hologram, params),
                                hologram,
                                POSE)
        first.redchi, first.chi2 = state.redchi, state.chi2
        mirror, _ = estimator._mirror(hologram, first)
        self.assertAlmostEqual(mirror.params['theta'], -0.2, delta=0.02)
        self.assertGreater(mirror.chi2 - first.chi2, 20.)
        best, mirror = estimator._challenge(hologram, first)
        self.assertGreater(best.params['theta'], 0.1)
        self.assertGreater(mirror.chi2 - best.chi2, 20.)

    def test_a_challenge_that_fits_better_takes_the_place(self):
        hologram = Hologram(self.image)
        best = self.estimator.result.best
        wrong = {**best.params, 'theta': -best.params['theta']}
        model = self.estimator._model(hologram, wrong)
        held = self.estimator._pose(model, hologram, ['x_p', 'y_p', 'phi'])
        found, mirror = self.estimator._challenge(hologram, held)
        # as good as the best fit, along the valley of the shape and the tilt
        self.assertGreater(held.chi2, best.chi2 + 1000.)
        self.assertLess(found.chi2, best.chi2 + 10.)
        self.assertGreater(found.params['theta'], 0.4)
        self.assertGreater(mirror.chi2, found.chi2 + 1000.)

    def test_a_cell_below_the_focal_plane_is_found_there(self):
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=self.instrument)
        model.particle.properties = {**TRUTH, 'z_p': -TRUTH['z_p']}
        noise = np.random.default_rng(1).normal(size=coordinates.shape[1])
        image = (model.hologram() + NOISE * noise).reshape(SIZE, SIZE)
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=self.instrument))
        hologram = Hologram(image)
        sphere = estimator._effective_sphere(hologram)
        self.assertAlmostEqual(sphere['z_p'], -TRUTH['z_p'], delta=15.)
        self.assertGreater(sphere['n_p'], self.instrument.n_m)

    def test_fits_that_agree_end_the_search_whatever_the_noise(self):
        # a noise that is too low is no reason to repeat the same fit
        class Fits(CapsuleEstimator):
            count = 0

            def _refine(self, *args, **kwargs):
                # the last stage alone polishes the fit that was found
                self.count += kwargs.get('first_stage', 0) < 3
                return super()._refine(*args, **kwargs)

        instrument = Instrument(wavelength=0.532,
                                magnification=0.1,
                                n_m=1.33,
                                noise=0.4 * NOISE)
        estimator = Fits(model=TMatrixLorenzMie(instrument=instrument))
        result = estimator.estimate(Hologram(self.image))
        self.assertGreater(estimator.result.best.redchi, 4.)
        self.assertLessEqual(estimator.count, 4)
        self.assertAlmostEqual(result['z_p'], TRUTH['z_p'], delta=3.)

    def test_the_effective_sphere_is_not_a_speck(self):
        # a tiny sphere of a high index scatters like a cell
        speck = pd.Series({'x_p': 25., 'y_p': 24., 'z_p': 165.,
                           'a_p': 0.03, 'n_p': 3.1})
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=self.instrument))
        module = 'pylorenzmie.analysis.CapsuleEstimator'
        found = []
        for limit in (100., 1.6):
            with mock.patch(f'{module}.Estimator.estimate',
                            return_value=speck), \
                    mock.patch(f'{module}._MAX_INDEX', limit), \
                    mock.patch(f'{module}._HEIGHTS', (1.,)):
                found.append(estimator._effective_sphere(
                    Hologram(self.image)))
        self.assertGreater(found[0]['n_p'], 1.6)     # what it would be
        self.assertEqual(found[1]['n_p'], estimator.n_prior)
        self.assertGreater(found[1]['a_p'], 0.3)
        self.assertAlmostEqual(found[1]['z_p'], TRUTH['z_p'], delta=30.)

    def test_the_spherical_aberration_is_found_with_the_cell(self):
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
        model = AberratedTMatrixLorenzMie(coordinates=coordinates,
                                          instrument=self.instrument,
                                          spherical=2.)
        # lower than the other cell, so that the image has the steep rays
        truth = {**TRUTH, 'z_p': -60.}
        model.particle.properties = truth
        noise = np.random.default_rng(1).normal(size=coordinates.shape[1])
        image = (model.hologram() + NOISE * noise).reshape(SIZE, SIZE)
        start = AberratedTMatrixLorenzMie(instrument=self.instrument)
        estimator = CapsuleEstimator(model=start, vary=('spherical',))
        result = estimator.estimate(Hologram(image))
        self.assertAlmostEqual(result['spherical'], 2., delta=0.3)
        self.assertAlmostEqual(result['z_p'], truth['z_p'], delta=2.)
        self.assertAlmostEqual(result['a_p'], truth['a_p'], delta=0.05)
        self.assertLess(estimator.result.best.redchi, 1.15)

    def test_the_aberrations_of_the_model_reach_every_calculator(self):
        model = AberratedTMatrixLorenzMie(instrument=self.instrument,
                                          spherical=1.5)
        estimator = CapsuleEstimator(model=model)
        coordinates = TMatrixLorenzMie.meshgrid((5, 5))
        for sphere in (False, True):
            made = estimator._calculator(coordinates, sphere=sphere)
            self.assertEqual(made.properties['spherical'], 1.5)
        made = self.estimator._calculator(coordinates)
        self.assertNotIn('spherical', made.properties)

    def test_an_aberration_that_the_model_lacks_is_refused(self):
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=self.instrument),
            vary=('spherical',))
        with self.assertRaises(ValueError):
            estimator.estimate(Hologram(self.image))

    def test_angles_are_canonical(self):
        theta, phi = self.estimate['theta'], self.estimate['phi']
        # canonical form: the same angles, to rounding
        self.assertAlmostEqual(canonical(theta, phi)[0], theta, places=12)
        self.assertAlmostEqual(canonical(theta, phi)[1], phi, places=12)

    def test_properties_before_an_estimate(self):
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=self.instrument))
        self.assertEqual(estimator.properties, {})


@unittest.skipIf(CapsuleEstimator is None, 'numba is not available')
class TestSeedsThatTheModelRefuses(unittest.TestCase):

    def test_a_seed_is_shortened_until_the_field_converges(self):
        instrument = Instrument(wavelength=0.447,
                                magnification=0.1,
                                n_m=1.34,
                                noise=NOISE)
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=instrument))
        hologram = Hologram(np.ones((21, 21)))
        # k r_max = 34.8: below max_size, and the field does not converge
        params = {'x_p': 10., 'y_p': 10., 'z_p': 150., 'a_p': 0.5,
                  'l_p': 2.7, 'n_p': 1.39, 'theta': 0.6, 'phi': 0.9}
        model = estimator._computable(hologram, params)
        self.assertLess(params['l_p'], 2.7)
        self.assertEqual(model.single().l_p, params['l_p'])
        self.assertLessEqual(model.accuracy, model.max_error)

    def test_a_seed_that_cannot_be_computed_raises(self):
        instrument = Instrument(wavelength=0.447,
                                magnification=0.1,
                                n_m=1.34,
                                noise=NOISE)
        estimator = CapsuleEstimator(
            model=TMatrixLorenzMie(instrument=instrument))
        hologram = Hologram(np.ones((21, 21)))
        params = {'x_p': 10., 'y_p': 10., 'z_p': 150., 'a_p': 3.,
                  'l_p': 2.7, 'n_p': 1.39, 'theta': 0.6, 'phi': 0.9}
        with self.assertRaises(ModelDomainError):
            estimator._computable(hologram, params)


@unittest.skipIf(CapsuleEstimator is None, 'numba is not available')
class TestCapsuleTracker(unittest.TestCase):

    def frames(self, poses):
        instrument = microscope()
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=instrument)
        rng = np.random.default_rng(2)
        images = []
        for pose in poses:
            model.particle.properties = {**TRUTH, **pose}
            noise = NOISE * rng.normal(size=coordinates.shape[1])
            images.append((model.hologram() + noise).reshape(SIZE, SIZE))
        return images

    def tracker(self, **kwargs):
        instrument = microscope()
        shape = {k: TRUTH[k] for k in ('a_p', 'l_p', 'n_p')}
        return CapsuleTracker(instrument=instrument, shape=shape, **kwargs)

    def test_track_follows_the_pose(self):
        poses = [{'x_p': 25.4 + 0.5 * i, 'theta': 0.6 + 0.05 * i}
                 for i in range(3)]
        start = {k: TRUTH[k] for k in ('x_p', 'y_p', 'z_p', 'theta', 'phi')}
        start['theta'] += 0.04
        start['x_p'] += 0.3
        frames = self.tracker().track(self.frames(poses), start)
        self.assertEqual(len(frames), 3)
        for frame, pose in zip(frames, poses, strict=True):
            self.assertAlmostEqual(frame.pose['x_p'], pose['x_p'], delta=0.1)
            theta = frame.pose['theta']
            self.assertAlmostEqual(theta, pose['theta'], delta=0.03)
            self.assertLess(frame.redchi, 1.15)

    def scene(self, places):
        '''Images that are larger than the region, of a cell that moves.'''
        coordinates = TMatrixLorenzMie.meshgrid((90, 120))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=microscope())
        rng = np.random.default_rng(4)
        for x_p, y_p in places:
            model.particle.properties = {**TRUTH, 'x_p': x_p, 'y_p': y_p}
            noise = NOISE * rng.normal(size=coordinates.shape[1])
            yield (model.hologram() + noise).reshape(90, 120)

    def follow(self, places):
        start = {**TRUTH, 'x_p': places[0][0], 'y_p': places[0][1]}
        images = self.scene(places)
        return list(self.tracker().follow(images, start, radius=25))

    def test_follow_finds_a_cell_that_moves_far(self):
        # from one image to the next, by more than half of the region
        places = [(40.2, 40.7), (55.1, 47.3), (72.6, 52.2), (74.9, 38.8)]
        frames = self.follow(places)
        self.assertEqual(len(frames), 4)
        for frame, (x_p, y_p) in zip(frames, places, strict=True):
            self.assertAlmostEqual(frame.pose['x_p'], x_p, delta=0.1)
            self.assertAlmostEqual(frame.pose['y_p'], y_p, delta=0.1)
            self.assertLess(frame.redchi, 1.2)

    def test_follow_ends_when_the_cell_leaves_the_image(self):
        places = [(100., 40.), (114., 40.), (128., 40.), (142., 40.)]
        frames = self.follow(places)
        self.assertEqual(len(frames), 2)
        self.assertAlmostEqual(frames[1].pose['x_p'], 114., delta=0.2)

    def test_track_finds_the_tilt_of_a_cell_that_turns(self):
        # the pose of the first frame leads to the wrong tilt in the second
        poses = [{'theta': 0.6}, {'theta': -0.7}, {'theta': 0.5}]
        images = self.frames(poses)
        start = {k: TRUTH[k] for k in ('x_p', 'y_p', 'z_p', 'theta', 'phi')}
        frames = self.tracker().track(images, start)
        for frame, pose in zip(frames, poses, strict=True):
            self.assertAlmostEqual(frame.pose['theta'],
                                   pose['theta'],
                                   delta=0.05)
            self.assertGreater(frame.dchi2, 20.)

    def test_the_tracker_has_the_spherical_aberration(self):
        tracker = self.tracker(spherical=1.5)
        pose = {k: TRUTH[k] for k in ('x_p', 'y_p', 'z_p', 'theta', 'phi')}
        model = tracker._model(Hologram(np.ones((9, 9))), pose)
        self.assertEqual(model.spherical, 1.5)

    def test_joint_shape_takes_regions_and_leaves_pixels_out(self):
        poses = [{'theta': 0.3}, {'theta': 0.9}]
        images = self.frames(poses)
        images[0][5:9, 5:9] = np.nan
        corners = [(0., 0.), (100., 50.)]
        holograms = [Hologram(image, corner=corner)
                     for image, corner in zip(images, corners, strict=True)]
        starts = [{**TRUTH, **pose, 'x_p': TRUTH['x_p'] + corner[0],
                   'y_p': TRUTH['y_p'] + corner[1]}
                  for pose, corner in zip(poses, corners, strict=True)]
        tracker = self.tracker()
        tracker.shape = {**tracker.shape, 'l_p': 1.7}
        shape, frames, redchi = tracker.joint_shape(holograms,
                                                    starts,
                                                    iterations=2,
                                                    free=('l_p',))
        self.assertAlmostEqual(shape['l_p'], TRUTH['l_p'], delta=0.05)
        self.assertEqual(shape['n_p'], TRUTH['n_p'])
        self.assertAlmostEqual(frames[1].pose['x_p'],
                               TRUTH['x_p'] + 100.,
                               delta=0.1)
        self.assertLess(redchi, 1.1)
        with self.assertRaises(ValueError):
            tracker.joint_shape(holograms, starts, free=())

    def test_joint_shape_starts_from_a_shape_nearby(self):
        poses = [{'theta': 0.3}, {'theta': 0.9}]
        images = self.frames(poses)
        tracker = self.tracker()
        tracker.shape = {'a_p': 0.52, 'l_p': 1.7, 'n_p': 1.395}
        starts = [{**TRUTH, **pose} for pose in poses]
        fit = tracker.joint_shape(images, starts, iterations=2)
        shape, frames, redchi = fit
        self.assertEqual(tracker.shape, shape)
        self.assertAlmostEqual(shape['a_p'], TRUTH['a_p'], delta=0.03)
        self.assertAlmostEqual(shape['l_p'], TRUTH['l_p'], delta=0.2)
        self.assertAlmostEqual(shape['n_p'], TRUTH['n_p'], delta=0.01)
        self.assertLess(redchi, 1.15)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
