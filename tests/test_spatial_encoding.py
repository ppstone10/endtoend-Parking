"""空间编码、旧权重兼容与纯感知A/B边界。"""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from model import build_model
from model.spatial_encoding import bev_sine_position_encoding
from training.checkpoint import load_model_checkpoint, initialize_model_from_checkpoint
from training.config import load_training_run_config
from scripts.preflight_spatial_encoding import CONFIGS, validate_pair


class TestSpatialEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def make_model(self, **extra):
        return build_model('net-v2', dict(max_horizon=4, hidden_dim=16,
                           base_channels=4, attention_heads=4, **extra))

    def test_cell_centres_and_axis_order(self):
        pos = bev_sine_position_encoding(2, 3, 4, device='cpu', dtype=torch.float64)
        self.assertEqual(pos.shape, (1, 6, 4))
        grid = pos.reshape(2, 3, 4)
        self.assertAlmostEqual(float(grid[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(grid[1, 0, 0]), -1.0)
        self.assertLess(float(grid[0, 0, 2]), 0)
        self.assertGreater(float(grid[0, 2, 2]), 0)
        self.assertTrue(torch.equal(grid[0, :, :2], grid[0, :1, :2].expand(3, 2)))

    def test_legacy_none_is_exact_and_position_adds_no_parameters(self):
        torch.manual_seed(11)
        legacy = self.make_model()
        torch.manual_seed(11)
        control = self.make_model(spatial_encoding='none')
        torch.manual_seed(11)
        candidate = self.make_model(spatial_encoding='sine_2d')
        for name, value in legacy.state_dict().items():
            self.assertTrue(torch.equal(value, control.state_dict()[name]))
            self.assertTrue(torch.equal(value, candidate.state_dict()[name]))
        inputs = (torch.randn(1, 5, 12, 20), torch.randn(1, 3), torch.randn(1, 2))
        a, b = legacy(*inputs), control(*inputs)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.allclose(a, candidate(*inputs)))

    def test_only_attention_key_gets_position_and_gradients_flow(self):
        model = self.make_model(spatial_encoding='sine_2d')
        captured = []
        hook = model.cross_attention.register_forward_pre_hook(
            lambda module, args: captured.append(args))
        inputs = (torch.randn(2, 5, 12, 20), torch.randn(2, 3), torch.randn(2, 2))
        prediction = model.forward_with_stop(*inputs)
        hook.remove()
        query, key, value = captured[0]
        expected = bev_sine_position_encoding(12, 20, 16, device=key.device, dtype=key.dtype)
        self.assertTrue(torch.allclose(key - value, expected.expand_as(key), atol=2e-7))
        self.assertTrue(torch.equal(query[:, 0], model.condition_query(torch.cat(inputs[1:], dim=1))))
        loss = prediction.points.square().mean() + prediction.stop_logits.square().mean()
        loss.backward()
        for parameter in (model.enc1[0].weight, model.condition_query.weight, model.decoder.stop_head.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)

    def test_invalid_mode_and_dimension(self):
        with self.assertRaisesRegex(ValueError, 'spatial_encoding'):
            self.make_model(spatial_encoding='unknown')
        with self.assertRaisesRegex(ValueError, '4'):
            build_model('net-v2', dict(hidden_dim=6, attention_heads=2, spatial_encoding='sine_2d'))

    def test_checkpoint_roundtrip_and_cross_mode_initialization_rejected(self):
        config = dict(max_horizon=4, hidden_dim=16, base_channels=4, attention_heads=4,
                      spatial_encoding='sine_2d')
        model = build_model('net-v2', config)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'runs') as directory:
            path = Path(directory) / 'model.pt'
            torch.save(dict(schema_version=1, model_name='net-v2', model_config=config,
                            model_state=model.state_dict()), path)
            loaded = load_model_checkpoint(path)
            inputs = (torch.randn(1, 5, 12, 20), torch.randn(1, 3), torch.randn(1, 2))
            self.assertTrue(torch.equal(model(*inputs), loaded.model(*inputs)))
            with self.assertRaises(ValueError):
                initialize_model_from_checkpoint(self.make_model(), path, model_name='net-v2',
                                                model_config={**config, 'spatial_encoding': 'none'})

    def test_pair_configs_only_change_position_and_output(self):
        # 配对语义可在无研究数据的checkout里验证，数据存在性由真实预检覆盖。
        with patch('training.config._resolve_existing_file',
                   side_effect=lambda base, section, key: (base / section[key]).resolve()):
            configs = {arm: load_training_run_config(path) for arm, path in CONFIGS.items()}
        validate_pair(configs)
        configs['position'].model_config['target_channel'] = 'geometry'
        with self.assertRaisesRegex(ValueError, 'image'):
            validate_pair(configs)

    def test_position_model_uses_existing_training_runner(self):
        from tests.test_training_runner import _write_dataset
        from training.runner import run_training_from_yaml

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'runs') as directory:
            root = Path(directory)
            _write_dataset(root / 'train.npz', 2)
            _write_dataset(root / 'val.npz', 1)
            config = root / 'run.yaml'
            config.write_text(
                'model:\n  name: net-v2\n  config: {bev_channels: 5, max_horizon: 2, '
                'dt: 0.1, hidden_dim: 16, base_channels: 4, attention_heads: 4, spatial_encoding: sine_2d}\n'
                'data: {train: train.npz, val: val.npz, batch_size: 1}\n'
                'training: {epochs: 1, patience: 1, seed: 7, balance_stop_loss: false, stop_target_mode: cumulative}\n'
                'output: {directory: run}\n', encoding='utf-8')
            report = run_training_from_yaml(config)
            self.assertEqual(report['status'], 'completed')
            loaded = load_model_checkpoint(root / 'run/last.pt')
            self.assertEqual(loaded.model.spatial_encoding, 'sine_2d')

    def test_training_launcher_rejects_unverified_manifest_before_training(self):
        import json
        from scripts.train_spatial_encoding import prepare_training
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'runs') as directory:
            report = Path(directory) / 'report.json'
            report.write_text(json.dumps(dict(status='passed', qualification='software_preflight_only',
                                             code_sha256={})), encoding='utf-8')
            with patch('training.config._resolve_existing_file',
                       side_effect=lambda base, section, key: (base / section[key]).resolve()):
                with self.assertRaisesRegex(ValueError, '身份'):
                    prepare_training('control', report)

    def test_training_launcher_checks_overwrite_resume_and_source_drift(self):
        from dataclasses import replace
        import json
        from scripts.train_spatial_encoding import prepare_training
        from scripts.preflight_spatial_encoding import ROOT, sha256

        with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as directory:
            root = Path(directory)
            fixture = root / 'data.npz'
            fixture.write_bytes(b'identity fixture')
            with patch('training.config._resolve_existing_file', return_value=fixture):
                configs = {arm: replace(load_training_run_config(path), output_dir=root / arm)
                           for arm, path in CONFIGS.items()}
            paths = ['model/variants.py', 'model/spatial_encoding.py',
                     'scripts/preflight_spatial_encoding.py', 'scripts/train_spatial_encoding.py',
                     *[str(p.relative_to(ROOT)) for p in CONFIGS.values()]]
            report = dict(status='passed', qualification='software_preflight_only',
                          code_sha256={p: sha256(ROOT / p) for p in paths},
                          torch_version=torch.__version__,
                          inputs={s: dict(path=str(fixture), sha256=sha256(fixture)) for s in ('train', 'val')})
            report_path = root / 'report.json'
            report_path.write_text(json.dumps(report), encoding='utf-8')
            with patch('scripts.train_spatial_encoding.load_training_run_config',
                       side_effect=lambda path: configs['control' if path == CONFIGS['control'] else 'position']):
                self.assertEqual(prepare_training('control', report_path).output_dir, root / 'control')
                (root / 'control').mkdir()
                with self.assertRaisesRegex(ValueError, '覆盖'):
                    prepare_training('control', report_path)
                with self.assertRaisesRegex(ValueError, '恢复'):
                    prepare_training('control', report_path, resume=True)
                (root / 'control/last.pt').write_bytes(b'checkpoint identity checked by Trainer')
                self.assertEqual(prepare_training('control', report_path, resume=True).resume_from,
                                 root / 'control/last.pt')
                (root / 'control/report.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, '恢复'):
                    prepare_training('control', report_path, resume=True)
                report['code_sha256']['model/variants.py'] = 'wrong'
                report_path.write_text(json.dumps(report), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '变化'):
                    prepare_training('position', report_path)


if __name__ == '__main__':
    unittest.main()
