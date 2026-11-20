"""单次选轨内复用纯私有预演；用逐状态、逐指令对照验证。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_cell_clear_recovery as cell
from experiments import portfolio_selective_value as selective
from experiments import portfolio_continuation as replay
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_failure_attribution as attribution
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore,exploration_lock,verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


class CachedRecoverySource(cell.CellClearRecoverySource):
    def begin(self,start,goal):
        self.cache_hits=0
        self._preview_cache=None
        super().begin(start,goal)

    def _features(self,returns,poses,path):
        features=super()._features(returns,poses,path)
        if self._preview_cache is None:
            self._preview_cache=(path,poses.copy())
        return features

    def next_trajectory(self,state):
        # 仅一次选轨调用内，真实MPC状态/随机流不变，所有预演都在副本执行。
        self._preview_cache=None
        original=short.preview_candidate
        def preview(mpc,current,path,*args,**kwargs):
            if (mpc is self.mpc and current is state and getattr(mpc,'nominal_preview',False)
                    and not args and not kwargs and self._preview_cache is not None
                    and path is self._preview_cache[0]):
                self.cache_hits+=1
                return self._preview_cache[1].copy()
            return original(mpc,current,path,*args,**kwargs)
        with patch.object(short,'preview_candidate',new=preview):
            return super().next_trajectory(state)


def run(output,previous):
    parent=full.ROOT/'portfolio-cell-clear-full-20261120'
    source=paired.read(parent/'plan.json');hashes=dict(source['hashes'])
    for path in (Path(__file__),parent/'report.json',parent/'plan.json',previous/'report.json'):
        hashes[str(path.resolve())]=short.sha256(path)
    indices=[0,53,172,183,205,257,279,292]
    plan=dict(hashes=hashes,indices=indices,budget_seconds=5400,scope='paired_state_control_equality_and_timing')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and paired.read(output/'plan.json')!=plan: raise ValueError('Plan changed')
    atomic_write_json(output/'plan.json',plan);attribution.verify_hashes(hashes)
    with exploration_lock(output):
        used=paired.read(output/'execution.json')['active_elapsed_seconds'] if (output/'execution.json').exists() else paired.read(previous/'execution.json')['active_elapsed_seconds']
        budget=full.EvaluationBudget(5400,used,output)
        store=ExplorationStore(output,lambda:None,budget)
        protocol=source['protocol'];path=Path(protocol['data'])
        data,manifest=DatasetGenerator.load(path),load_dataset_manifest(path)
        vehicle=VehicleConfig(**manifest['vehicle_model']);_,models,head=collection.load_models(protocol)
        try:
            for ordinal,index in enumerate(indices):
                arms=[('plain',cell.CellClearRecoverySource),('cached',CachedRecoverySource)]
                if ordinal%2: arms.reverse()
                for name,source_type in arms:
                    def evaluate(attempt):
                        result,source_,mpc,_=selective.execute(index,data,manifest,vehicle,models,head,protocol,budget,source_type)
                        states=np.array([s.to_array() for s in result.record.states])
                        commands=np.array([[c.v,c.omega] for c in result.record.cmds])
                        np.savez_compressed(attempt/'trace.npz',states=states,commands=commands)
                        return dict(index=index,success=bool(result.success),failure=result.failure,steps=result.steps,
                            selection_ms=source_.call_ms,counts=dict(source_.counts),search=dict(mpc.search_counts),
                            intervention=source_.intervention,cache_hits=getattr(source_,'cache_hits',0))
                    store.execute(f'{name}-{index}',evaluate)
            timings={'plain':[],'cached':[]};hits=0
            for index in indices:
                plain,pa=verify_unit(output/'units'/f'plain-{index}')
                cached,ca=verify_unit(output/'units'/f'cached-{index}')
                for key in ('index','success','failure','steps','counts','search','intervention'):
                    assert plain[key]==cached[key],(index,key)
                with np.load(pa/'trace.npz') as left,np.load(ca/'trace.npz') as right:
                    np.testing.assert_array_equal(left['states'],right['states'])
                    np.testing.assert_array_equal(left['commands'],right['commands'])
                timings['plain'].extend(plain['selection_ms']);timings['cached'].extend(cached['selection_ms']);hits+=cached['cache_hits']
            attribution.verify_hashes(hashes)
            assert hits>0
            atomic_write_json(output/'report.json',dict(status='completed',exact_trace_pairs=len(indices),cache_hits=hits,
                latency={k:full.latency_summary(v) for k,v in timings.items()},cumulative_seconds=budget.elapsed(),
                limitation='8 representative paired episodes; no new full-set uniform timing benchmark'))
            print('EXACT PAIRS',len(indices),'HITS',hits,'LATENCY',{k:full.latency_summary(v) for k,v in timings.items()},flush=True)
        finally: budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=full.ROOT/'portfolio-recovery-seed-audit-20261120')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.previous)
