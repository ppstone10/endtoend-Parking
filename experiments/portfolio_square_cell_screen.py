"""格面积对照短测，仅复用完全未进入走廊过滤分支的旧单元。"""

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

from experiments import portfolio_square_cell_filter as square
from experiments import portfolio_occupancy_study as study
from experiments import reflected_prediction_study as paired
from experiments.exploration_store import ExplorationStore, verify_unit
from training.reporting import atomic_write_json


def reusable(row):
    return not row['filter_counts'] and not row['filter_events']


def run(root):
    previous = root / 'corridor' / 'screen-h1-s0'
    old_plan, report = paired.read(previous/'plan.json'), paired.read(previous/'report.json')
    if report['status'] != 'completed':
        raise ValueError('需要完成的外接圆保护面板')
    study.attribution.verify_hashes(old_plan['hashes'])
    archived = study.full.by_index(report['episodes'])
    reused = []
    output = root / 'square-cell'
    output.mkdir(exist_ok=True)
    if not (output/'execution.json').exists():
        states = [paired.read(p) for p in root.rglob('execution.json')]
        atomic_write_json(output/'execution.json', max(states, key=lambda v:v['active_elapsed_seconds']))
    old_inputs = study.inputs
    def inputs():
        protocol, baseline, hashes = old_inputs()
        hashes[str(Path(__file__).resolve())] = study.short.sha256(Path(__file__))
        return protocol, baseline, hashes
    class ReuseStore(ExplorationStore):
        def execute(self, key, operation):
            i = int(key.removeprefix('task-'))
            if i not in archived or not reusable(archived[i]):
                return super().execute(key,operation)
            self.verify_identity(); self.budget.check()
            # Both controller variants call the identical parent _solve whenever
            # corridor_active is false; square-cell fields are then never read.
            # Empty filter_counts certifies every actual solve used that branch.
            row, _ = verify_unit(previous/'units'/key)
            if row != archived[i]:
                raise ValueError('复用单元与报告不符')
            shutil.copytree(previous/'units'/key, self.units/key)
            restored = verify_unit(self.units/key)
            reused.append(i)
            print('REUSE NO CORRIDOR',i,flush=True)
            return restored
    with patch.object(study,'inputs',new=inputs),patch.object(study,'ExplorationStore',ReuseStore):
        square.run(root,'screen',1,0)
    new_plan = paired.read(output/'screen-h1-s0'/'plan.json')
    if any(new_plan['hashes'].get(p) != digest for p,digest in old_plan['hashes'].items()):
        raise ValueError('复用依赖身份变化')
    atomic_write_json(output/'screen-h1-s0'/'reuse-manifest.json',dict(indices=reused,
        count=len(reused),source=str(previous.resolve()),reason='identical_parent_branch_no_corridor',
        source_plan_sha256=study.short.sha256(previous/'plan.json')))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output)
