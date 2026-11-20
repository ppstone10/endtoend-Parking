"""只否决预演车身侵入当前占据格中心的新后备候选。"""

import argparse
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import patch

import torch

from experiments import portfolio_reorientation_screen as trial
from experiments import portfolio_selective_value as selective
from experiments import portfolio_recovery_witness as witness
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_selection_study as short
from experiments import portfolio_continuation as replay
from experiments import reflected_prediction_study as paired


def choose_clear(parent,options):
    selected=trial.choose(parent,options)
    return selected if selected is not None and options[selected]['observed_gap']>=0. else None


class ObservedClearRecoverySource(handoff.NominalPreviewSource):
    def begin(self,start,goal):
        self.intervention=None
        super().begin(start,goal)

    def next_trajectory(self,state):
        if self.intervention is not None: return super().next_trajectory(state)
        started=time.perf_counter();observed=[];counts=self.counts.copy()
        capture=self.sensor_pipeline.capture_bev
        def remember(*args):
            observed.append(capture(*args));return observed[-1]
        with patch.object(self.sensor_pipeline,'capture_bev',new=remember):
            selected,_=super().next_trajectory(state)
        arm,=self.counts-counts
        if arm=='position':
            points=short.occupied_in_world(observed[0],state)
            def describe(path):
                with patch.object(self.mpc,'nominal_preview',True):
                    poses=short.preview_candidate(self.mpc,state,path)
                f=short.risk_features(points,poses,self._goal,path,self.vehicle.length,self.vehicle.width)
                return dict(risk=float(short.probabilities(*self.head,f[None])[0]),
                            movement=float(f[9]),observed_gap=float(f[0]))
            parent=describe(selected)
            if parent['risk']>=.65:
                snapshot=replay.Snapshot(self.mpc.search_counts['solves'],state,self.mpc,
                    self.sensor_pipeline,observed[0],arm,selected,False)
                paths=[witness.reference(snapshot,self.vehicle,0.,w) for w in (-.15,.15)]
                options=[describe(p) for p in paths]
                pick=choose_clear(parent,options)
                if pick is not None:
                    name=('rotate_negative','rotate_positive')[pick]
                    self.counts[arm]-=1
                    if not self.counts[arm]: del self.counts[arm]
                    self.counts[name]+=1;self.used_previous=False
                    self.intervention=dict(step=snapshot.step,arm=name,parent=parent,alternative=options[pick])
                    selected=paths[pick]
        ms=(time.perf_counter()-started)*1000;self.call_ms[-1]=ms
        return selected,ms


def run(output,previous,screen=None):
    # 旧实验源码保持冻结；组合根只增加本模块身份，不重写旧计划。
    original_read=paired.read
    base_path=(replay.BASE/'plan.json').resolve()
    def frozen_read(path):
        value=original_read(path)
        if Path(path).resolve()==base_path:
            value=deepcopy(value)
            source=Path(__file__).resolve()
            value['hashes'][str(source)]=short.sha256(source)
        return value
    with patch.object(paired,'read',new=frozen_read),patch.object(trial,'RecoverySource',ObservedClearRecoverySource):
        trial.run(output,previous,screen)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=selective.full.ROOT/'portfolio-reorientation-screen-20261120')
    parser.add_argument('--screen',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.previous,args.screen)
