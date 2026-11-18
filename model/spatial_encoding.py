"""BEV 栅格中心的固定二维正余弦编码；不包含环境或目标真值。"""

from __future__ import annotations

import math

import torch


def bev_sine_position_encoding(
    height: int, width: int, hidden_dim: int, *, device, dtype: torch.dtype,
) -> torch.Tensor:
    """返回 (1,H*W,D)，x沿行从前到后递减，y沿列从右到左递增。

    每个轴占一半通道，sin/cos交错。坐标按各轴视野归一化到(-pi,pi)，
    仅表达栅格位置，不假定未观测区域自由，也不查询仿真地图。
    """
    if height <= 0 or width <= 0 or hidden_dim <= 0 or hidden_dim % 4:
        raise ValueError('空间编码要求正的H/W以及4的倍数hidden_dim')
    # 在float32以上计算三角函数，最终与注意力特征dtype一致。
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    frequency = torch.pow(10000.0, -torch.arange(
        hidden_dim // 4, device=device, dtype=work_dtype) / (hidden_dim // 4))
    x = (1 - (torch.arange(height, device=device, dtype=work_dtype) + .5) * 2 / height) * math.pi
    y = ((torch.arange(width, device=device, dtype=work_dtype) + .5) * 2 / width - 1) * math.pi
    x_phase = x[:, None] * frequency
    y_phase = y[:, None] * frequency
    x_code = torch.stack((x_phase.sin(), x_phase.cos()), dim=-1).flatten(1)
    y_code = torch.stack((y_phase.sin(), y_phase.cos()), dim=-1).flatten(1)
    position = torch.cat((x_code[:, None, :].expand(-1, width, -1),
                          y_code[None, :, :].expand(height, -1, -1)), dim=-1)
    return position.reshape(1, height * width, hidden_dim).to(dtype=dtype)
