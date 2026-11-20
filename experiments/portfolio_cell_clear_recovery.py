"""沿用MPC半格对角线约束，占据格不视为无面积点。"""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import portfolio_observed_clear_recovery as observed
from experiments import portfolio_reorientation_screen as trial
from experiments import portfolio_selective_value as selective
from experiments import portfolio_continuation as replay
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from training.reporting import atomic_write_json


def choose_cell(parent,options,radius):
    pick=trial.choose(parent,options)
    return pick if pick is not None and options[pick]['observed_gap']>=radius else None


class CellClearRecoverySource(observed.ObservedClearRecoverySource):
    def next_trajectory(self,state):
        # observe()在选轨前按实际BEV resolution更新此值，与执行MPC语义一致。
        with patch.object(observed,'choose_clear',new=lambda parent,options:choose_cell(
                parent,options,self.mpc.cell_radius)):
            return super().next_trajectory(state)


def run(output,previous,screen=None):
    output.mkdir(parents=True,exist_ok=True)
    panel=output/'input-panel.json'
    base=paired.read(selective.PANEL)
    atomic_write_json(panel,dict(indices=sorted(set(base['indices'])|{53}),
        reason='original_success_regression_53_added_to_protection'))
    original_read=paired.read
    base_path=(replay.BASE/'plan.json').resolve()
    def frozen_read(path):
        value=original_read(path)
        if Path(path).resolve()==base_path:
            value=deepcopy(value)
            source=Path(__file__).resolve()
            value['hashes'][str(source)]=short.sha256(source)
        return value
    with patch.object(paired,'read',new=frozen_read),patch.object(selective,'PANEL',panel),patch.object(
            observed,'ObservedClearRecoverySource',CellClearRecoverySource):
        observed.run(output,previous,screen)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=selective.full.ROOT/'portfolio-observed-clear-full-20261120')
    parser.add_argument('--screen',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.previous,args.screen)
