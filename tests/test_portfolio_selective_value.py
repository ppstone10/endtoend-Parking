import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import portfolio_selective_value as selective
from experiments.portfolio_recovery_witness import reference
from experiments import portfolio_selective_calibration as calibration
from experiments.portfolio_reorientation_data import eligible
from experiments.portfolio_reorientation_screen import choose as choose_recovery
from experiments.portfolio_observed_clear_recovery import choose_clear
from experiments.portfolio_cell_clear_recovery import choose_cell
from experiments import portfolio_calibration_runner as calibration_runner
from interfaces import VehicleState


class TestSelectiveValue(unittest.TestCase):
    def test_one_dissenting_model_prevents_switch(self):
        values = np.array([[[.05,.2,.75]],[[.1,.2,.7]],[[.2,.1,.7]]])
        self.assertEqual(selective.choose_consensus(values,[2]),(2,0))

    def test_all_models_must_support_the_same_candidate(self):
        values=np.array([[[.05,.2,.75],[.05,.3,.65]],
                         [[.05,.5,.45],[.05,.3,.65]],
                         [[.05,.2,.75],[.05,.3,.65]]])
        self.assertEqual(selective.choose_consensus(values,[1,4]),(4,4))

    def test_no_eligible_candidate_retains_original(self):
        self.assertEqual(selective.choose_consensus(np.empty((3,0,3)),[]),(0,0))

    def test_geometry_uses_relative_coordinates_and_periodic_angles(self):
        poses=np.column_stack((np.linspace(0,1,11),np.zeros(11),np.zeros(11)))
        points=np.array([[0.,2.],[1.,-2.],[2.,3.]])
        state=SimpleNamespace(v=.2,omega=.1)
        vehicle=SimpleNamespace(length=6.,width=3.)
        mpc=SimpleNamespace(nominal_preview=False)
        snapshot=SimpleNamespace(state=state,bev=None,mpc=mpc)
        goal=SimpleNamespace(x=4.,y=1.,yaw=.3)
        with patch.object(selective.short,"occupied_in_world",return_value=points),patch.object(
                selective.short,"preview_candidate",return_value=poses):
            original=selective.geometry_features(snapshot,None,"position",goal,vehicle)
        shifted=poses.copy();shifted[:,:2]+=[10.,-3.];shifted[:,2]+=2*np.pi
        goal=SimpleNamespace(x=14.,y=-2.,yaw=.3)
        with patch.object(selective.short,"occupied_in_world",return_value=points+[10.,-3.]),patch.object(
                selective.short,"preview_candidate",return_value=shifted):
            transformed=selective.geometry_features(snapshot,None,"position",goal,vehicle)
        np.testing.assert_allclose(original,transformed,atol=1e-6)

    def test_recovery_reference_is_generated_with_original_vehicle_model(self):
        snapshot=SimpleNamespace(state=VehicleState(0.,0.,0.,0.,0.))
        vehicle=SimpleNamespace(vehicle_model_kwargs=lambda: dict(max_v=1.,max_omega=1.))
        path=reference(snapshot,vehicle,-.25,0.)
        self.assertEqual(path.points.shape,(21,3))
        self.assertEqual(path.dt,.1)
        np.testing.assert_allclose(path.points[-1],[-.5,0.,0.],atol=1e-6)

    def test_rotation_probe_does_not_translate_vehicle(self):
        snapshot=SimpleNamespace(state=VehicleState(2.,3.,0.,0.,0.))
        vehicle=SimpleNamespace(vehicle_model_kwargs=lambda: dict(max_v=1.,max_omega=1.))
        path=reference(snapshot,vehicle,0.,.3)
        np.testing.assert_allclose(path.points[-1],[2.,3.,.6],atol=1e-6)

    def test_inner_calibration_never_fits_heldout_parent(self):
        tasks=[dict(task_id=str(i),scene='S4',success=bool(i%2),index=i) for i in range(12)]
        def fit(training,_rich,_budget):
            return {t['task_id'] for t in training}
        def assess(held,decide):
            self.assertFalse({t['task_id'] for t in held} & current_training[0])
            return [dict(original=False,recoverable=True,top_arrival=True,first={},success=True) for t in held]
        current_training=[set()]
        def remember_fit(*args):
            current_training[0]=fit(*args);return current_training[0]
        with patch.object(selective,'fit_ensemble',side_effect=remember_fit),patch.object(
                calibration.preference,'assess',side_effect=assess):
            gate,_=calibration.calibrate(tasks,None)
        self.assertEqual(gate,(.55,.05))

    def test_no_inner_gain_means_abstention(self):
        tasks=[dict(task_id=str(i),scene='S4',success=bool(i%2),index=i) for i in range(12)]
        def assess(held,_decide):
            return [dict(original=False,recoverable=False,top_arrival=False,first=None,success=False) for t in held]
        with patch.object(selective,'fit_ensemble',return_value=None),patch.object(
                calibration.preference,'assess',side_effect=assess):
            gate,_=calibration.calibrate(tasks,None)
        self.assertEqual(gate,(1.,0.))

    def test_angular_recovery_is_eligible_but_stationary_hold_is_not(self):
        def option(movement,angle):
            return dict(features=[0.]*9+[movement,angle])
        options=[option(.5,.0),option(0.,.1),option(0.,0.),option(.3,0.)]
        self.assertEqual(eligible(0,options),[1,3])

    def test_existing_risk_and_motion_gates_reject_unsafe_or_stationary_recovery(self):
        parent=dict(risk=.99,movement=.8)
        self.assertEqual(choose_recovery(parent,[dict(risk=.004,movement=.49)]),0)
        self.assertIsNone(choose_recovery(parent,[dict(risk=.004,movement=0.)]))
        self.assertIsNone(choose_recovery(parent,[dict(risk=.8,movement=.5)]))
        self.assertIsNone(choose_recovery(dict(risk=.2,movement=.8),[dict(risk=.0,movement=.5)]))

    def test_observed_overlap_veto_does_not_reselect_or_use_risk_as_clearance(self):
        parent=dict(risk=.99,movement=.8)
        options=[dict(risk=.01,movement=.5,observed_gap=-.02),dict(risk=.2,movement=.5,observed_gap=.3)]
        self.assertIsNone(choose_clear(parent,options))
        options[0]['observed_gap']=0.
        self.assertEqual(choose_clear(parent,options),0)

    def test_cell_radius_uses_grid_extent_not_just_center(self):
        parent=dict(risk=.99,movement=.8)
        radius=.25/np.sqrt(2.)
        option=dict(risk=.01,movement=.5,observed_gap=.028)
        self.assertIsNone(choose_cell(parent,[option],radius))
        option['observed_gap']=radius
        self.assertEqual(choose_cell(parent,[option],radius),0)

    def test_calibration_budget_creates_file_and_can_resume(self):
        with TemporaryDirectory(dir='runs/verification') as directory:
            root=Path(directory)
            self.assertTrue(root.resolve().is_relative_to(Path.cwd().resolve()))
            def fake_run(output,_exploration,_recovery):
                b=calibration_runner.full.EvaluationBudget(30,0.,output/'execution.json')
                b.save()
            with patch.object(calibration_runner.calibration,'run',side_effect=fake_run):
                calibration_runner.run(root,root/'input',root/'prior')
                self.assertTrue((root/'execution.json').is_file())
                calibration_runner.run(root,root/'input',root/'prior')

    def test_calibration_preserves_legacy_directory(self):
        with TemporaryDirectory(dir='runs/verification') as directory:
            root=Path(directory)
            self.assertTrue(root.resolve().is_relative_to(Path.cwd().resolve()))
            (root/'execution.json').mkdir()
            with self.assertRaisesRegex(ValueError,'new output'):
                calibration_runner.run(root,root/'input',root/'prior')
            self.assertTrue((root/'execution.json').is_dir())
