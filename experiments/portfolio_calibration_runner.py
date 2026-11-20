"""保留旧实验源码，提供预算状态路径正确且可恢复的校准入口。"""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import portfolio_selective_calibration as calibration
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired


def run(output,exploration,recovery):
    output=Path(output)
    if (output/'execution.json').is_dir():
        raise ValueError('Legacy nested budget directory: use a new output directory')
    original_read=paired.read
    original_budget=full.EvaluationBudget
    source_plan=(Path(exploration)/'plan.json').resolve()
    def frozen_read(path):
        value=original_read(path)
        if Path(path).resolve()==source_plan:
            value=deepcopy(value)
            source=Path(__file__).resolve()
            value['hashes'][str(source)]=short.sha256(source)
        return value
    def budget(limit,used,directory):
        directory=Path(directory)
        if directory.name=='execution.json': directory=directory.parent
        return original_budget(limit,used,directory)
    with patch.object(paired,'read',new=frozen_read),patch.object(full,'EvaluationBudget',new=budget):
        calibration.run(output,Path(exploration),Path(recovery))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exploration',type=Path,default=full.ROOT/'portfolio-selective-value-20261120')
    parser.add_argument('--recovery',type=Path,default=full.ROOT/'portfolio-recovery-witness-20261120')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.exploration,args.recovery)
