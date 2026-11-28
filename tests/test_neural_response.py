import unittest

from interfaces import GoalPose, VehicleState
from planner import RectangleFootprintCollisionChecker
from experiments.neural_response_cadence import FirstStepClock
from sim import ParkingEnvironment
from sim.tasks import DynamicObstacleEvent


class ResponseTests(unittest.TestCase):
    def test_fixed_event_does_not_read_progress_or_fire_before_first_step(self):
        env = ParkingEnvironment(40)
        checker = RectangleFootprintCollisionChecker(env, vehicle_length=2, vehicle_width=1,
            collision_margin=0, resolution=.1)
        clock = FirstStepClock(env, VehicleState(0, 0, 0), GoalPose(10, 0, 0),
            DynamicObstacleEvent(.9, 5, 0), checker, checker)
        clock.update(VehicleState(8, 0, 0))
        self.assertIsNone(clock.applied)
        clock.step_count = 1
        clock.update(VehicleState(.1, 0, 0))
        self.assertEqual(clock.applied['step'], 1)
        self.assertEqual(len(env.obstacles), 1)
        self.assertLess(clock.applied['progress'], .9)
        clock.update(VehicleState(.2, 0, 0))
        self.assertEqual(len(env.obstacles), 1)


if __name__ == '__main__': unittest.main()
