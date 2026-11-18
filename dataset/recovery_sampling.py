"""固定机动预算下保护回溯与场景覆盖，避免按任务索引截断。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def select_stratified_recoveries(metadata, *, seed=20261018):
    original, maneuvers, seen = [], defaultdict(list), set()
    for index, item in enumerate(metadata):
        recovery = item.get("recovery")
        if not recovery:
            original.append(index)
            continue
        if not recovery.get("source_task_id") or "rollout_step" not in recovery:
            raise ValueError("恢复样本缺少source_task_id/rollout_step")
        identity = (recovery["source_task_id"], int(recovery["rollout_step"]))
        if identity in seen:
            raise ValueError("重复恢复来源状态")
        seen.add(identity)
        maneuvers[str(item.get("difficulty", {}).get("maneuver", "unknown"))].append(index)
    if not maneuvers.get("forward") or not maneuvers.get("reverse"):
        raise ValueError("恢复样本必须同时包含前进与倒车")
    target = min(len(maneuvers[name]) for name in ("forward", "reverse"))
    rng = np.random.default_rng(seed)
    selected = list(original)
    for maneuver in sorted(maneuvers):
        indices = maneuvers[maneuver]
        if maneuver not in ("forward", "reverse") or len(indices) == target:
            selected.extend(indices)
            continue
        protected = [i for i in indices if metadata[i]["recovery"].get("trigger") == "collision_backtrack"]
        if len(protected) > target:
            raise ValueError("碰撞回溯保护量超过机动预算")
        chosen = set(protected)
        pools = defaultdict(list)
        for index in indices:
            if index not in chosen:
                item = metadata[index]
                pools[(str(item.get("scene_name", "unknown")),
                       str(item["recovery"].get("trigger", "unknown")))].append(index)
        covered = {str(metadata[i].get("scene_name", "unknown")) for i in chosen}
        for scene in sorted({key[0] for key in pools} - covered):
            if len(chosen) >= target:
                raise ValueError("机动预算不足以保留所有恢复场景")
            options = [i for key, pool in sorted(pools.items()) if key[0] == scene for i in pool]
            chosen.add(int(rng.choice(options)))
        remaining = {key: [i for i in pool if i not in chosen] for key, pool in pools.items()}
        total = sum(map(len, remaining.values()))
        budget = target-len(chosen)
        if budget:
            quotas = {key: int(np.floor(budget*len(pool)/total)) for key, pool in remaining.items()}
            ranked = sorted(remaining, key=lambda key: (-(budget*len(remaining[key])/total-quotas[key]), key))
            for key in ranked[:budget-sum(quotas.values())]:
                quotas[key] += 1
            for key in sorted(remaining):
                chosen.update(rng.permutation(remaining[key])[:quotas[key]].tolist())
        selected.extend(chosen)
    return sorted(selected), target
