"""现有风险头下的缓转参考后备候选；最多每回合新增一次。"""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import torch

from dataset import DatasetGenerator
from experiments import portfolio_selective_value as selective
from experiments import portfolio_recovery_witness as witness
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_continuation as replay
from experiments import portfolio_preference_data as collection
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore,exploration_lock,verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


def choose(parent, options):
    if parent['risk']<.65: return None
    allowed=[i for i,c in enumerate(options) if c['risk']<=parent['risk']-.35 and
             c['movement']>=max(.08,.3*parent['movement'])]
    return min(allowed,key=lambda i:options[i]['risk']) if allowed else None


class RecoverySource(handoff.NominalPreviewSource):
    def begin(self,start,goal):
        self.intervention=None
        super().begin(start,goal)

    def next_trajectory(self,state):
        if self.intervention is not None:
            return super().next_trajectory(state)
        started=time.perf_counter()
        capture=self.sensor_pipeline.capture_bev
        observed=[];counts=self.counts.copy()
        def remember(*args):
            observed.append(capture(*args));return observed[-1]
        with patch.object(self.sensor_pipeline,'capture_bev',new=remember):
            selected,ms=super().next_trajectory(state)
        arm,=self.counts-counts
        if arm=='position':
            points=short.occupied_in_world(observed[0],state)
            def describe(path):
                with patch.object(self.mpc,'nominal_preview',True):
                    poses=short.preview_candidate(self.mpc,state,path)
                f=short.risk_features(points,poses,self._goal,path,self.vehicle.length,self.vehicle.width)
                return dict(risk=float(short.probabilities(*self.head,f[None])[0]),movement=float(f[9]))
            parent=describe(selected)
            if parent['risk']>=.65:
                snapshot=selective.replay.Snapshot(self.mpc.search_counts['solves'],state,self.mpc,
                    self.sensor_pipeline,observed[0],arm,selected,False)
                paths=[witness.reference(snapshot,self.vehicle,0.,w) for w in (-.15,.15)]
                options=[describe(p) for p in paths]
                pick=choose(parent,options)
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
    baseline=full.by_index(paired.read(replay.BASE/'report.json')['episodes'])
    base=paired.read(replay.BASE/'plan.json');protocol=base['protocol']
    if screen is not None:
        screened=paired.read(screen/'report.json')
        if (screened['comparison']['lost'] or screened['comparison']['success']<=screened['comparison']['baseline_success']
                or screened['comparison']['collision']>=screened['comparison']['baseline_collision']
                or any(n for k,n in screened['outcomes'].items() if k not in ('success','collision'))):
            raise ValueError('Screen did not qualify')
        indices=list(range(300))
    else:
        ids=paired.read(selective.PANEL)['indices'];indices=[172]+[i for i in ids if i!=172]
    hashes={**base['hashes'],str(Path(__file__).resolve()):short.sha256(Path(__file__)),
            str(Path(witness.__file__).resolve()):short.sha256(Path(witness.__file__))}
    for path in (previous/'report.json',previous/'plan.json',Path(selective.__file__),selective.PANEL):
        hashes[str(path.resolve())]=short.sha256(path)
    plan=dict(indices=indices,hashes=hashes,protocol=protocol,once=True,budget_seconds=5400)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and paired.read(output/'plan.json')!=plan: raise ValueError('Plan changed')
    attribution.verify_hashes(hashes);atomic_write_json(output/'plan.json',plan)
    with exploration_lock(output):
        progress=output/'execution.json'
        used=paired.read(progress)['active_elapsed_seconds'] if progress.exists() else paired.read(previous/'execution.json')['active_elapsed_seconds']+40
        budget=full.EvaluationBudget(5400,used,output)
        stamps={p:(Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in hashes}
        def verify():
            for p,stamp in stamps.items():
                stat=Path(p).stat()
                if (stat.st_size,stat.st_mtime_ns)!=stamp: raise ValueError('Input changed')
        store=ExplorationStore(output,verify,budget)
        data,manifest=DatasetGenerator.load(Path(protocol['data'])),load_dataset_manifest(Path(protocol['data']))
        vehicle=VehicleConfig(**manifest['vehicle_model']);_,models,head=collection.load_models(protocol)
        try:
            for index in indices:
                def evaluate(_):
                    result,source,mpc,_=selective.execute(index,data,manifest,vehicle,models,head,protocol,budget,RecoverySource)
                    row={k:getattr(result,k) for k in ('success','collision','failure','steps','final_pos_err','final_yaw_err')}
                    row.update(meta=baseline[index]['meta'],portfolio_counts=dict(source.counts),mpc_search=dict(mpc.search_counts),
                        selection_ms=source.call_ms,intervention=source.intervention)
                    if source.intervention is None: assert all(row[k]==baseline[index][k] for k in full.OUTCOME_KEYS)
                    return row
                row,_=store.execute(f'task-{index}',evaluate)
                print(index,row['failure'] or 'success',row['intervention'],flush=True)
            rows=[verify_unit(output/'units'/f'task-{i}')[0] for i in indices]
            report=full.outcome_report(baseline,rows,indices)
            atomic_write_json(output/'report.json',dict(status='completed',episodes=rows,**report,
                cumulative_seconds=budget.elapsed(),promoted=False))
            print(report['comparison'],flush=True)
        finally:
            budget.save();attribution.verify_hashes(hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=full.ROOT/'portfolio-reorientation-data-20261120-v2')
    parser.add_argument('--screen',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.previous,args.screen)
