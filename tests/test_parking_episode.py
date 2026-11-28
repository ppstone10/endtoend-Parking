import unittest

import numpy as np

from interfaces import ControlCmd, GoalPose, Trajectory, VehicleState
from runtime import TerminalChecker
from runtime.parking_episode import ParkingCompletionEngine


class Controller:
    dt = .1
    def reset(self): pass
    def compute(self, trajectory, state): return ControlCmd(1., 0.)


class Source:
    def begin(self, state, goal): pass
    def next_trajectory(self, state):
        return Trajectory(np.array([[0., 0., 0.], [.1, 0., 0.]]), .2), 0.


class Model:
    def step(self, state, command, dt):
        return VehicleState(state.x + command.v * dt, state.y, state.yaw, command.v, command.omega)


class ParkingEpisodeTests(unittest.TestCase):
    def engine(self, model=None, checker=None, max_steps=1):
        return ParkingCompletionEngine(vehicle_model=model or Model(), mpc=Controller(), source=Source(),
            terminal=TerminalChecker(.02, .1), max_steps=max_steps, collision_checker=checker)

    def test_full_drive_then_twenty_executed_stop_steps(self):
        result = self.engine().run(VehicleState(0, 0, 0), GoalPose(.1, 0, 0))
        self.assertTrue(result.success)
        self.assertEqual(result.steps, 21)
        self.assertEqual(result.meta['parking_completion']['driving_steps'], 1)
        self.assertEqual(result.record.cmds[0].v, 1.)
        self.assertTrue(all(c.v == c.omega == 0. for c in result.record.cmds[1:]))

    def test_failed_drive_does_not_get_twenty_extra_driving_steps(self):
        result = self.engine().run(VehicleState(0, 0, 0), GoalPose(2., 0, 0))
        self.assertFalse(result.success)
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.meta['parking_completion']['completion_steps'], 0)

    def test_drift_fails_and_does_not_correct_pose(self):
        class Drift(Model):
            def step(self, state, command, dt):
                following = super().step(state, command, dt)
                if command.v == 0: following.x += .1
                return following
        result = self.engine(Drift()).run(VehicleState(0, 0, 0), GoalPose(.1, 0, 0))
        self.assertFalse(result.success)
        self.assertEqual(result.failure, 'completion_pose_lost')
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.record.cmds[-1].v, 0.)

    def test_collision_during_hold_takes_precedence(self):
        class Checker:
            def swept_segment_free(self, before, after): return before[0] != after[0]
        result = self.engine(checker=Checker()).run(VehicleState(0, 0, 0), GoalPose(.1, 0, 0))
        self.assertFalse(result.success)
        self.assertTrue(result.collision)
        self.assertEqual(result.failure, 'collision')


if __name__ == '__main__': unittest.main()
