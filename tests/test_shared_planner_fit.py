"""真实小模型的epoch恢复，不重做已提交更新或改写导出权重。"""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model.shared_planner import SharedNeuralPlanner, load_shared_planner
from training.shared_planner_fit import fit, choose_epoch


class SharedFitTests(unittest.TestCase):
    def test_lower_loss_cannot_replace_native_stop_preserving_epoch(self):
        initial = dict(loss=1., emitted_joint_supported=2)
        history = [dict(validation=dict(loss=.8, emitted_joint_supported=3)),
                   dict(validation=dict(loss=.5, emitted_joint_supported=1))]
        self.assertEqual(choose_epoch(history, initial, "coordinates"), (0, True))

    def test_no_native_support_in_s8_does_not_pass_coordinates_gate(self):
        initial = dict(loss=1., emitted_joint_supported=0, by_scene={})
        history = [dict(validation=dict(loss=.5, emitted_joint_supported=0,
            by_scene={"S8_weigh_station": dict(eligible_heads=2, emitted_joint_supported=0)}))]
        self.assertEqual(choose_epoch(history, initial, "coordinates"), (0, False))

    def test_completed_epoch_resume_skips_optimizer_steps(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(41)
            initial = SharedNeuralPlanner(head_names=["position", "continued"], max_horizon=4,
                hidden_dim=16, base_channels=4, attention_heads=4)
            samples = [dict(sample_id=f"t{i}", parent_id=f"p{i}", partition="fit" if i < 2 else "holdout",
                bev=np.zeros((5, 8, 8), np.float32), goal=np.ones(3), state=np.zeros(2),
                points=np.ones((2, 4, 3)), mask=np.ones((2, 4)), outcomes=np.array([[1., 0.], [1., 0.]]),
                eligible=np.ones(2, dtype=bool)) for i in range(3)]
            plan = dict(head_names=list(initial.head_names), hashes={}, protocol={})
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                bank = root / "bank"
                bank.mkdir()
                for filename in ("plan.json", "report.json", "independent-review.json"):
                    (bank / filename).write_text("{}", encoding="utf-8")
                output = root / "fit"
                with (patch("training.shared_planner_fit.checked_bank", return_value=(plan, samples)),
                      patch("training.shared_planner_fit.initial_model", side_effect=lambda *args: (deepcopy(initial), {}))):
                    first = fit(output, bank, phase="coordinates", epochs=2, batch_size=1,
                                learning_rate=.001, seconds=60)
                    before = {name: value.clone() for name, value in load_shared_planner(output / "candidate.pt").state_dict().items()}
                    with patch("torch.optim.Adam.step", side_effect=AssertionError("不应重新执行已完成更新")):
                        resumed = fit(output, bank, phase="coordinates", epochs=2, batch_size=1,
                                      learning_rate=.001, seconds=60, resume=True)
                self.assertEqual(first["best_validation"], resumed["best_validation"])
                after = load_shared_planner(output / "candidate.pt").state_dict()
                self.assertTrue(all(torch.equal(value, after[name]) for name, value in before.items()))
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
