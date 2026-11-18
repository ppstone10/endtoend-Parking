import unittest
import numpy as np
from controller import MPCController
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.future_reference_study import compare_episodes, run_study
from interfaces import VehicleState


class TestFutureReferenceMPC(unittest.TestCase):
    def test_future_motion_matches_future_reference_without_one_step_lag(self):
        old = MPCController(dt=.1, horizon=2, w_v=0., w_omega=0.)
        new = FutureReferenceMPC(dt=.1, horizon=2, w_v=0., w_omega=0.)
        points = np.array([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]])
        controls = np.array([[1., 0., 1., 0.]])
        state = VehicleState(0., 0., 0., 0., 0.)
        self.assertGreater(old._batch_cost(controls, old._reference_points(points, 0), state)[0], 0)
        self.assertAlmostEqual(new._batch_cost(controls, new._reference_points(points, 0), state)[0], 0)
        self.assertIsNone(new._progress_idx)
        np.testing.assert_array_equal(points[:, 0], [0., .1, .2])

    def test_single_point_and_terminal_padding_do_not_overrun(self):
        model = FutureReferenceMPC(horizon=3)
        point = np.array([[1., 2., .3]])
        np.testing.assert_array_equal(model._reference_points(point, 0), np.repeat(point, 3, axis=0))
        path = np.vstack((np.zeros((1, 3)), point))
        np.testing.assert_array_equal(model._reference_points(path, 1), np.repeat(point, 3, axis=0))

    def test_paired_review_rejects_duplicate_or_changed_identity(self):
        row = dict(meta=dict(dataset_index=2, scene_name="S8", tol_pos=.2),
                   success=False, collision=True)
        candidate = dict(meta=row["meta"].copy(), success=True, collision=False)
        result = compare_episodes([row], [candidate], [2])
        self.assertEqual(result["gained"], [2])
        self.assertEqual(result["baseline_collision"], 1)
        self.assertEqual(result["collision"], 0)
        with self.assertRaises(ValueError):
            compare_episodes([row], [candidate, candidate], [2])
        candidate["meta"]["tol_pos"] = .3
        with self.assertRaises(ValueError):
            compare_episodes([row], [candidate], [2])

    def test_full_panel_cannot_silently_expand_multiple_seeds(self):
        with self.assertRaises(ValueError):
            run_study("not_read.json", "not_created", list(range(300)), [0, 1])
        with self.assertRaises(ValueError):
            run_study("not_read.json", "not_created", [0], [0], 1501)


if __name__ == '__main__':
    unittest.main()
