"""只使用当前BEV占据的控制输出过滤；不接默认控制器。"""

from collections import Counter

import numpy as np

from experiments.portfolio_mpc_handoff import NominalPreviewMPC


def pose_gaps(poses, points, half_extent):
    """完整定向矩形到点的有符号欧氏距离，支持批量位姿。"""
    poses = np.asarray(poses)
    if not len(points):
        return np.full(poses.shape[:-1], np.inf)
    delta = points - poses[..., None, :2]
    c, s = np.cos(poses[..., 2, None]), np.sin(poses[..., 2, None])
    along = np.abs(delta[..., 0] * c + delta[..., 1] * s) - half_extent[0]
    side = np.abs(-delta[..., 0] * s + delta[..., 1] * c) - half_extent[1]
    signed = np.hypot(np.maximum(along, 0.), np.maximum(side, 0.)) + np.minimum(
        np.maximum(along, side), 0.)
    return signed.min(axis=-1)


def swept_gaps(sequences, state, points, half_extent, dt, prefix):
    """各线性转移4个区间中点，扣去区间内最远角点运动上界。"""
    controls = np.asarray(sequences).reshape(len(sequences), -1, 2)
    pose = np.tile(state.to_array()[:3], (len(controls), 1))
    minimum = np.full(len(controls), np.inf)
    corner = np.linalg.norm(half_extent)
    for k in range(prefix):
        v, omega = controls[:, k].T
        displacement = np.column_stack((v * np.cos(pose[:, 2]), v * np.sin(pose[:, 2]), omega)) * dt
        # Distance to a rigid rectangle is Lipschitz in translation and corner rotation.
        bound = (np.abs(v) + corner * np.abs(omega)) * dt / 8.
        for fraction in (.125, .375, .625, .875):
            gap = pose_gaps(pose + fraction * displacement, points, half_extent) - bound
            minimum = np.minimum(minimum, gap)
        pose += displacement
    return minimum


class OccupancyFilteredMPC(NominalPreviewMPC):
    """保留名义风险预演，仅在实际输出侵入占据时按原cost改选。"""

    def __init__(self, *, filter_steps=1, **kwargs):
        super().__init__(**kwargs)
        if not 1 <= filter_steps <= self.horizon:
            raise ValueError("filter_steps必须落在控制时域内")
        self.filter_steps = filter_steps
        self.filter_counts = Counter()
        self.filter_events = []
        self._filter_bank = None

    def _batch_cost(self, samples, ref, state):
        costs = super()._batch_cost(samples, ref, state)
        if self._filter_bank is not None:
            self._filter_bank.append((samples.copy(), costs.copy()))
        return costs

    def _solve(self, initial, ref, state):
        if self.nominal_preview:
            return super()._solve(initial, ref, state)
        self._filter_bank = []
        try:
            nominal = super()._solve(initial, ref, state)
            bank = self._filter_bank
        finally:
            self._filter_bank = None
        self.filter_counts["solves"] += 1
        if not len(self.points):
            self.filter_counts["unobserved"] += 1
            return nominal
        current_gap = float(pose_gaps(state.to_array()[:3], self.points, self.half_extent))
        threshold = min(current_gap, self.cell_radius)
        if current_gap < self.cell_radius:
            self.filter_counts["initial_occupied"] += 1
        def gaps(values):
            return swept_gaps(values, state, self.points, self.half_extent, self.dt, self.filter_steps)
        nominal_gap = float(gaps(nominal[None])[0])
        if nominal_gap >= threshold - 1e-10:
            return nominal

        self.filter_counts["triggered"] += 1
        samples = np.concatenate([s for s, _ in bank])
        costs = np.concatenate([c for _, c in bank])
        order = np.argsort(costs, kind="stable")[:64]
        candidates = [*samples[order], initial.copy(), np.zeros_like(initial)]
        names = ["sample"] * len(order) + ["warm_start", "zero"]
        # Fixed low-speed support is independent of tasks/scenes/results.
        for v in (-.5, 0., .5):
            for omega in (-.3, -.15, 0., .15, .3):
                if v == omega == 0.:
                    continue
                candidates.append(np.tile([np.clip(v, -self.max_v, self.max_v),
                                           np.clip(omega, -self.max_omega, self.max_omega)], self.horizon))
                names.append("constant")
        candidates = np.stack(candidates)
        clearance = gaps(candidates)
        eligible = np.flatnonzero(clearance >= threshold - 1e-10)
        if not len(eligible):
            raise ValueError("当前观测下无不加深侵入的候选，拒绝伪装为安全动作")
        candidate_cost = super()._batch_cost(candidates[eligible], ref, state)
        chosen = int(eligible[np.argmin(candidate_cost)])
        self.filter_counts[names[chosen]] += 1
        self.filter_events.append(dict(step=self.filter_counts["solves"] - 1,
            selected=names[chosen], nominal_gap=nominal_gap, selected_gap=float(clearance[chosen]),
            threshold=threshold, current_gap=current_gap))
        return candidates[chosen].copy()
