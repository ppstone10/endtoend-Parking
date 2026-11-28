"""沿head维批处理独立GRU，保留各头参数和原逐点采样顺序。"""

from __future__ import annotations

import torch


def decode_independent_heads(heads, context, *, teacher_points=None,
                             teacher_forcing_ratio=0., sampling_generator=None):
    if not 0. <= teacher_forcing_ratio <= 1.:
        raise ValueError("teacher_forcing_ratio必须在[0,1]内")
    count, batch, horizon = len(heads), len(context), heads[0].max_horizon
    if any(head.max_horizon != horizon for head in heads):
        raise ValueError("批处理轨迹头必须使用相同horizon")
    if teacher_points is not None and teacher_points.shape != (batch, count, horizon, 3):
        raise ValueError("teacher_points必须为(B,K,N,3)")

    def stack_linear_parameters(attribute):
        layers = [getattr(head, attribute) for head in heads]
        return torch.stack([layer.weight for layer in layers]).transpose(1, 2), torch.stack([layer.bias for layer in layers])

    def apply_head_linear(values, weights):
        matrix, bias = weights
        return torch.bmm(values, matrix) + bias[:, None]

    initial_weights = stack_linear_parameters("context_projection")
    input_weights = stack_linear_parameters("input_projection")
    point_weights, stop_weights = stack_linear_parameters("point_head"), stack_linear_parameters("stop_head")
    cells = [head.gru_cell for head in heads]
    input_gate = (torch.stack([cell.weight_ih for cell in cells]).transpose(1, 2),
                  torch.stack([cell.bias_ih for cell in cells]))
    hidden_gate = (torch.stack([cell.weight_hh for cell in cells]).transpose(1, 2),
                   torch.stack([cell.bias_hh for cell in cells]))
    shared_context = context[None].expand(count, -1, -1)
    hidden = apply_head_linear(shared_context, initial_weights).tanh()
    previous = context.new_zeros(count, batch, 3)
    masks = None
    if teacher_points is not None and 0. < teacher_forcing_ratio < 1.:
        # 与原head外循环/step内循环同序调用rand，恢复后仍消费同一随机流。
        masks = torch.stack([torch.stack([torch.rand((batch, 1), device=context.device,
            generator=sampling_generator) < teacher_forcing_ratio for _ in range(horizon)]) for _ in heads])
    points, stops = [], []
    for step in range(horizon):
        decoder_input = apply_head_linear(torch.cat((shared_context, previous), dim=-1), input_weights).tanh()
        input_reset, input_update, input_new = apply_head_linear(decoder_input, input_gate).chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_new = apply_head_linear(hidden, hidden_gate).chunk(3, dim=-1)
        reset, update = (input_reset + hidden_reset).sigmoid(), (input_update + hidden_update).sigmoid()
        candidate = (input_new + reset * hidden_new).tanh()
        hidden = candidate + update * (hidden - candidate)
        point = apply_head_linear(hidden, point_weights)
        points.append(point)
        stops.append(apply_head_linear(hidden, stop_weights).squeeze(-1))
        if teacher_points is None:
            previous = point
        elif teacher_forcing_ratio >= 1.:
            previous = teacher_points[:, :, step].transpose(0, 1)
        elif teacher_forcing_ratio <= 0.:
            previous = point.detach()
        else:
            previous = torch.where(masks[:, step], teacher_points[:, :, step].transpose(0, 1), point.detach())
    return torch.stack(points, dim=2).permute(1, 0, 2, 3), torch.stack(stops, dim=2).permute(1, 0, 2)
