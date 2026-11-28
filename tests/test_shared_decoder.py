"""独立多头批处理须与原GRU的前向/梯度/随机消费顺序相符。"""

from copy import deepcopy
import unittest

import torch

from model.shared_decoder import decode_independent_heads
from model.variants import _ConditionedGRUDecoder


class SharedDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_forward_backward_and_generator_match_independent_grus(self):
        for ratio in (None, 0., .5, 1.):
            torch.manual_seed(29)
            original = torch.nn.ModuleList([_ConditionedGRUDecoder(8, 8, 6) for _ in range(3)]).double()
            batched = deepcopy(original)
            context = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
            other_context = context.detach().clone().requires_grad_()
            target = None if ratio is None else torch.randn(2, 3, 6, 3, dtype=torch.float64)
            generator = torch.Generator().manual_seed(98)
            other_generator = torch.Generator().manual_seed(98)
            kwargs = dict(teacher_forcing_ratio=0. if ratio is None else ratio, sampling_generator=generator)
            expected = [head(context, teacher_points=None if target is None else target[:, i], **kwargs)
                        for i, head in enumerate(original)]
            expected_points = torch.stack([value.points for value in expected], dim=1)
            expected_stops = torch.stack([value.stop_logits for value in expected], dim=1)
            points, stops = decode_independent_heads(batched, other_context, teacher_points=target,
                teacher_forcing_ratio=0. if ratio is None else ratio, sampling_generator=other_generator)
            torch.testing.assert_close(points, expected_points, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(stops, expected_stops, atol=1e-12, rtol=1e-12)
            (points.square().mean() + stops.square().mean()).backward()
            (expected_points.square().mean() + expected_stops.square().mean()).backward()
            torch.testing.assert_close(context.grad, other_context.grad, atol=1e-12, rtol=1e-12)
            for (name, parameter), (other_name, other) in zip(original.named_parameters(), batched.named_parameters(), strict=True):
                self.assertEqual(name, other_name)
                torch.testing.assert_close(parameter.grad, other.grad, atol=1e-12, rtol=1e-12)
            self.assertTrue(torch.equal(generator.get_state(), other_generator.get_state()))


if __name__ == "__main__":
    unittest.main()
