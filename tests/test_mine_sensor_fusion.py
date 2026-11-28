import unittest

import numpy as np

from experiments.mine_sensor_fusion import fuse_frame, timestamp_skew_ms
from interfaces import BEVConfig


def example_frame():
    # Optical X = -ego Y, optical Y = 1 - ego Z, optical Z = ego X.
    camera_from_ego = np.array([[0, -1, 0, 0], [0, 0, -1, 1],
                                [1, 0, 0, 0], [0, 0, 0, 1]])
    intrinsics = np.array([[2, 0, 2], [0, 2, 2], [0, 0, 1]])
    points = np.array([[2, 0, 1, 0], [3, 0, 1, 0], [-2, 0, 1, 0], [2, 1, 0, 0]], float)
    rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    rgb[2, 2] = [255, 64, 0]
    probabilities = np.zeros((5, 5, 2), dtype=np.float32)
    probabilities[2, 2] = [.25, .75]
    return points, rgb, intrinsics, camera_from_ego, probabilities


class TestMineSensorFusion(unittest.TestCase):
    grid = BEVConfig(resolution=1, extent=(4, 4, 4, 4))

    def test_visibility_and_aggregation(self):
        points, rgb, intrinsics, camera_from_ego, probabilities = example_frame()
        result = fuse_frame(points, rgb, intrinsics, camera_from_ego, grid=self.grid,
                            ground_z=.1, depth_tolerance=.1, probabilities=probabilities)
        self.assertEqual(result.report['camera_in_frame'], 3)
        self.assertEqual(result.report['camera_visible'], 2)
        self.assertEqual(result.report['plane_comparable_points'], 3)
        self.assertAlmostEqual(result.report['plane_displacement_px']['median'], 2 / 3)
        self.assertEqual(result.report['rgb_supported_bev_cells'], 2)
        self.assertEqual(result.arrays['lidar_bev'][0, 1, 4], 1)
        self.assertFalse(result.arrays['camera_support'][1, 4])
        self.assertTrue(result.arrays['camera_support'][2, 4])
        np.testing.assert_allclose(result.arrays['rgb_bev'][:, 2, 4], [1, 64 / 255, 0])
        np.testing.assert_allclose(result.arrays['semantic_bev'][:, 2, 4], [.25, .75])
        self.assertEqual(result.arrays['lidar_bev'][0, 2, 5], 0)
        self.assertTrue(result.arrays['camera_support'][2, 5])

    def test_reference_errors_use_the_same_visible_image_domain(self):
        points, rgb, intrinsics, camera_from_ego, _ = example_frame()
        references = np.array([0, 2]), np.array([[2, 2], [2, 2]])
        result = fuse_frame(points, rgb, intrinsics, camera_from_ego, grid=self.grid,
                            ground_z=.1, depth_tolerance=.1, references=references)
        errors = result.report['reference_reprojection']
        self.assertEqual(errors['annotated_points'], 2)
        self.assertEqual(errors['paired_points'], 1)
        self.assertEqual(errors['calibrated_error_px']['median'], 0)
        self.assertEqual(errors['plane_error_px']['p95'], 1)

    def test_reflected_extrinsic_is_rejected(self):
        points, rgb, intrinsics, camera_from_ego, _ = example_frame()
        camera_from_ego[0] *= -1
        with self.assertRaisesRegex(ValueError, '外参'):
            fuse_frame(points, rgb, intrinsics, camera_from_ego, grid=self.grid,
                       ground_z=.1, depth_tolerance=.1)

    def test_timestamp_audit_and_rejection(self):
        self.assertIsNone(timestamp_skew_ms(None, None, 50))
        self.assertAlmostEqual(timestamp_skew_ms(12, 12.02, 50), 20)
        with self.assertRaisesRegex(ValueError, '时间戳'):
            timestamp_skew_ms(12, None, 50)
        with self.assertRaisesRegex(ValueError, '同步'):
            timestamp_skew_ms(12., 12.08, 50)
