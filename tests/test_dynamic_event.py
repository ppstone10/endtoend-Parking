import unittest
import numpy as np

from interfaces import ControlCmd, GoalPose, VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime.dynamic_event import OccupancyEventClock
from sim import DifferentialDriveModel, ParkingEnvironment
from sim.tasks import DynamicObstacleEvent


class DynamicEventTests(unittest.TestCase):
    def clock(self, trigger=None):
        env = ParkingEnvironment(40)
        checks = [RectangleFootprintCollisionChecker(env, vehicle_length=2, vehicle_width=1,
                  collision_margin=margin, resolution=.1) for margin in (0., .2)]
        return OccupancyEventClock(env, VehicleState(0, 0, 0), GoalPose(10, 0, 0),
            DynamicObstacleEvent(.5, 5, 0), *checks, trigger_progress=trigger)

    def test_event_not_visible_before_trigger_and_only_added_once(self):
        clock = self.clock()
        clock.update(VehicleState(4, 0, 0))
        self.assertEqual(len(clock.env.obstacles), 0)
        clock.update(VehicleState(5, 0, 0))
        self.assertEqual(len(clock.env.obstacles), 1)
        self.assertTrue(clock.applied['spawn_physical_overlap'])
        clock.update(VehicleState(6, 0, 0))
        self.assertEqual(len(clock.env.obstacles), 1)

    def test_early_event_is_separate_and_does_not_move_obstacle(self):
        clock = self.clock(.2)
        clock.update(VehicleState(2, 0, 0))
        self.assertFalse(clock.applied['spawn_physical_overlap'])
        self.assertEqual((clock.obstacle.x, clock.obstacle.y), (5, 0))

    def test_world_updates_at_transition_start(self):
        clock = self.clock(.2)
        model = DifferentialDriveModel(max_v=2, max_omega=1)
        next_state = clock.advance(model, VehicleState(2, 0, 0), ControlCmd(1, 0), .1)
        self.assertEqual(clock.applied['step'], 0)
        self.assertEqual(clock.steps[0]['event_active'], True)
        self.assertAlmostEqual(next_state.x, 2.1)
        self.assertEqual(clock.step_count, 1)

    def test_wrong_dt_is_rejected(self):
        clock = self.clock()
        with self.assertRaises(ValueError):
            clock.advance(DifferentialDriveModel(max_v=2, max_omega=1), VehicleState(0, 0, 0), ControlCmd(0, 0), .2)


if __name__ == '__main__': unittest.main()
