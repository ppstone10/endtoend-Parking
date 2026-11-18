"""用于仿真对照的网络参考时间进度。"""

from experiments.future_reference_mpc import FutureReferenceMPC


class StartAtIssueMPC(FutureReferenceMPC):
    """发出新轨迹时，参考时间从零开始。"""

    def _advance_progress(self, points, state):
        if self._progress_idx is None:
            self._progress_idx = 0
            return 0
        return super()._advance_progress(points, state)


class ClockProgressMPC(FutureReferenceMPC):
    """按发出后的控制周期推进参考时间。"""

    def _advance_progress(self, points, state):
        progress = self._progress_idx
        self._progress_idx = 0 if progress is None else min(progress + 1, len(points) - 1)
        return self._progress_idx
