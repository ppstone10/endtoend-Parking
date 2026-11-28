"""同一查询内按实际执行效用排序；不跨父任务造候选对。"""

import torch
from torch.nn import functional as F


def candidate_ranking_loss(prediction, batch, margin=.1):
    if margin < 0:
        raise ValueError("排序margin不得为负")
    outcomes = batch["outcomes"]
    target = outcomes[..., 0] - 2. * outcomes[..., 1]
    ordered = target[:, :, None] > target[:, None, :]
    difference = prediction.utility[:, :, None] - prediction.utility[:, None, :]
    count = ordered.sum(dim=(1, 2))
    valid = count > 0
    if not valid.any():
        return prediction.utility.sum() * 0.
    loss = F.relu(margin - difference) * ordered
    per_query = loss.sum(dim=(1, 2)) / count.clamp_min(1)
    return per_query[valid].mean()
