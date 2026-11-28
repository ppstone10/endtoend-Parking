"""S4全域感知规划辅助对照与小规模同种子配对；不接默认入口。"""

import argparse
from collections import Counter
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_cell_clear_recovery as recovery
from experiments import portfolio_occupancy_study as study
from experiments import portfolio_perceived_plan_probe as probe
from experiments import portfolio_selective_value as selective
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


def run(root, mode):
    output = root / f'perceived-plan-{mode}'
    output.mkdir(exist_ok=False)
    protocol, baseline, hashes = study.inputs()
    for path in (Path(__file__), Path(probe.__file__)):
        hashes[str(path.resolve())] = study.short.sha256(path)
    if mode in ('s4','s8'):
        scene = 'S4_dump_area' if mode=='s4' else 'S8_weigh_station'
        indices = [i for i,r in baseline.items() if r['meta']['scene_name']==scene]
    else:
        indices = [172,184,192]
    seeds = [1,2] if mode=='seed' else [0]
    methods = ['baseline','hold'] if mode=='seed' else ['hold']
    units = [(i,seed,method) for i in indices for seed in seeds for method in methods]
    atomic_write_json(output/'plan.json',dict(task='T-155706',hashes=hashes,protocol=protocol,mode=mode,
        indices=indices,seeds=seeds,methods=methods,scope='perception_planning_auxiliary_not_network_learning'))
    with exploration_lock(root):
        previous = [paired.read(p)['active_elapsed_seconds'] for p in root.rglob('execution.json')]
        budget = study.full.EvaluationBudget(study.BUDGET_SECONDS,max(previous),output)
        store = ExplorationStore(output,lambda: study.attribution.verify_hashes(hashes),budget)
        data_path=Path(protocol['data'])
        data,manifest=DatasetGenerator.load(data_path),load_dataset_manifest(data_path)
        vehicle=VehicleConfig(**manifest['vehicle_model']);_,models,head=study.collection.load_models(protocol)
        rows=[]
        try:
            for i,seed,method in units:
                def evaluate(attempt):
                    source_type = probe.PerceivedPlanSource if method=='hold' else recovery.CellClearRecoverySource
                    start=time.perf_counter()
                    with patch.object(probe.PerceivedPlanSource,'hold',True):
                        result,source,mpc,_goal=selective.execute(i,data,manifest,vehicle,models,head,
                            dict(protocol,control_seed=protocol['control_seed']+seed),budget,source_type)
                    reference=source.probe_plan.points if method=='hold' and source.probe_plan is not None else np.empty((0,3))
                    np.savez(attempt/'trajectory.npz',start=data['states'][i],
                        states=np.array([s.to_array() for s in result.record.states]),
                        cmds=np.array([[c.v,c.omega] for c in result.record.cmds]),reference=reference)
                    row=dict(index=i,seed=seed,method=method,meta=baseline[i]['meta'],
                        plan=source.probe_status if method=='hold' else None,
                        seconds=time.perf_counter()-start,portfolio_counts=dict(source.counts),
                        **{k:getattr(result,k) for k in ('success','collision','failure','steps','final_pos_err','final_yaw_err')})
                    if seed==0 and method=='hold' and source.probe_plan is None:
                        assert all(row[k]==baseline[i][k] for k in study.full.OUTCOME_KEYS)
                    return row
                row,_=store.execute(f'task-{i}-s{seed}-{method}',evaluate)
                rows.append(row);print(i,seed,method,row['failure'] or 'success',row['steps'],row['plan'],flush=True)
            gained=[r['index'] for r in rows if mode!='seed' and r['success'] and not baseline[r['index']]['success']]
            lost=[r['index'] for r in rows if mode!='seed' and not r['success'] and baseline[r['index']]['success']]
            atomic_write_json(output/'report.json',dict(status='completed',rows=rows,
                outcomes=dict(Counter(r['failure'] or 'success' for r in rows)),gained=gained,lost=lost,
                cumulative_seconds=budget.elapsed(),promoted=False))
        except BaseException as exc:
            atomic_write_json(output/'report.json',dict(status='interrupted',error=str(exc),rows=rows,
                cumulative_seconds=budget.elapsed(),promoted=False))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--mode',choices=('s4','s8','seed'),default='s4')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.mode)
