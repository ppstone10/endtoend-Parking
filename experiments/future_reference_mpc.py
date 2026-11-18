"""仅供对照：将一步后的预测状态与一步后的参考对齐。"""
from controller import MPCController


class FutureReferenceMPC(MPCController):
    """进度仍指向当前参考点，代价窗口从其后一个控制采样开始。"""

    def _reference_points(self, points, start_idx):
        return super()._reference_points(points, min(start_idx+1, len(points)-1))
