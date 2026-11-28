"""原冻结收益实验的Windows原子写入适配，不更改任何规划或判分代码。"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import time
import uuid

from experiments import exploration_store
from experiments import shared_planner_benefit as core


def bounded_atomic_writer(original, *, attempts=20, sleep=time.sleep, failures=None):
    """只重试PermissionError下的同一JSON写入，最多约5秒；不重跑仿真。"""
    if attempts < 1:
        raise ValueError("原子写入次数必须为正")
    def write(path, value):
        for attempt in range(attempts):
            try:
                return original(path, value)
            except PermissionError:
                if failures is not None:
                    failures[str(path)] += 1
                if attempt + 1 == attempts:
                    raise
                sleep(min(.05 * (attempt + 1), .25))
    return write


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("action", choices=("run", "audit", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    args, _ = parser.parse_known_args()
    identity = dict(schema="shared-benefit-atomic-io-adapter-v1", adapter=str(Path(__file__).resolve()),
        adapter_sha256=core.digest(__file__), original_plan_sha256=core.digest(args.output / "plan.json"),
        max_attempts=20, retry_exception="PermissionError", simulation_retries=False,
        planning_or_scoring_modified=False)
    evidence_path = args.output / "io-adapter.json"
    if evidence_path.exists() and core.read(evidence_path) != identity:
        raise ValueError("写入适配或原计划身份不同，拒绝恢复")
    original = core.atomic_write_json
    failures = Counter()
    writer = bounded_atomic_writer(original, failures=failures)
    if not evidence_path.exists():
        writer(evidence_path, identity)
    # 三处都是同一原JSON写入函数的本地导入；预算、清单及进度均需允许短暂共享冲突。
    core.atomic_write_json = writer
    core.old.atomic_write_json = writer
    exploration_store.atomic_write_json = writer
    status = "failed"
    try:
        core.main()
        status = "completed"
    finally:
        writer(args.output / f"io-{args.action}-{uuid.uuid4().hex[:12]}.json",
               dict(status=status, action=args.action, **identity, transient_permission_errors=dict(failures)))


if __name__ == "__main__":
    main()
