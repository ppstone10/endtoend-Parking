import unittest
from interfaces import GoalPose, VehicleState
from runtime.parking_completion import ParkingCompletion


class ParkingCompletionTests(unittest.TestCase):
    def test_no_command_before_pose_arrival(self):
        p=ParkingCompletion(.3,.2)
        self.assertIsNone(p.command(VehicleState(1,0,0),GoalPose(0,0,0)))
        self.assertIsNone(p.command(VehicleState(0,0,1),GoalPose(0,0,0)))

    def test_request_is_zero_but_moving_observation_does_not_pass(self):
        p=ParkingCompletion(.3,.2,hold_seconds=2)
        goal=GoalPose(0,0,0);moving=VehicleState(0,0,0,.5,.2)
        cmd=p.command(moving,goal)
        self.assertEqual((cmd.v,cmd.omega),(0,0))
        for _ in range(30):p.observe(moving,goal,.1)
        self.assertFalse(p.complete)

    def test_continuous_execution_observations_and_reset(self):
        p=ParkingCompletion(.3,.2,hold_seconds=2)
        goal=GoalPose(0,0,0);state=VehicleState(0,0,0,0,0)
        p.command(state,goal)
        for _ in range(19):p.observe(state,goal,.1)
        self.assertFalse(p.complete)
        p.observe(state,goal,.1)
        self.assertTrue(p.complete)
        p.reset();self.assertFalse(p.complete);self.assertFalse(p.active)

    def test_drift_clears_hold_and_nonpositive_dt_rejected(self):
        p=ParkingCompletion(.3,.2,hold_seconds=1)
        goal=GoalPose(0,0,0);state=VehicleState(0,0,0)
        p.command(state,goal);p.observe(state,goal,.8)
        p.observe(VehicleState(1,0,0),goal,.1)
        self.assertEqual(p.held_seconds,0)
        self.assertIsNone(p.command(VehicleState(1,0,0),goal))
        with self.assertRaises(ValueError):p.observe(state,goal,0)


if __name__=='__main__':unittest.main()
