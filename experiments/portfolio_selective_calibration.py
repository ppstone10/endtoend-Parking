"""训练父任务内嵌套校准拒绝阈值；外层仍衡量首次干预损失。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_selective_value as selective
from experiments import portfolio_preference as preference
from experiments import portfolio_preference_data as collection
from experiments import portfolio_continuation as replay
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


GATES = [(g,h) for g in (.55,.45,.35,.25) for h in (.05,.10,.15)]


@torch.no_grad()
def decide(head, options, gate):
    eligible=preference.ranker.moving_alternatives(0,options)
    if not eligible: return 0,0
    models,center,scale=head
    x=(torch.tensor(selective.features(options,False))-center)/scale
    probabilities=np.stack([m(x[0],x[eligible]).softmax(-1).numpy() for m in models])
    gain=probabilities[:,:,preference.GAIN].min(0)
    harm=probabilities[:,:,preference.HARM].max(0)
    best=int(np.argmax(gain)); top=eligible[best]
    return top,top if gain[best]>=gate[0] and harm[best]<=gate[1] else 0


def calibrate(tasks,budget):
    rows={gate:[] for gate in GATES}
    for held in preference.folds_for(tasks):
        ids={t['task_id'] for t in held}
        training=[t for t in tasks if t['task_id'] not in ids]
        head=selective.fit_ensemble(training,False,budget)
        for gate in GATES:
            rows[gate].extend(preference.assess(held,lambda options:decide(head,options,gate)))
    metrics={gate:preference.summary(value) for gate,value in rows.items()}
    safe=[gate for gate,m in metrics.items() if m['first_lost']==0 and m['first_recovered']>0]
    gate=max(safe,key=lambda g:(metrics[g]['first_recovered'],-metrics[g]['switched'],g[0],-g[1])) if safe else (1.,0.)
    return gate,{str(g):m for g,m in metrics.items()}


def run(output,exploration,recovery):
    source=paired.read(exploration/'plan.json')
    tasks=paired.read(exploration/'enriched.json')['tasks']
    assert paired.read(exploration/'report.json')['status']=='rejected'
    hashes=dict(source['hashes'])
    for path in (Path(__file__),exploration/'plan.json',exploration/'enriched.json',recovery/'report.json'):
        hashes[str(path.resolve())]=short.sha256(path)
    plan=dict(hashes=hashes,gates=[list(g) for g in GATES],nested=True,scope='base_features_only',
              budget_seconds=5400,indices=source['panel'])
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and paired.read(output/'plan.json')!=plan: raise ValueError('Plan changed')
    attribution.verify_hashes(hashes)
    atomic_write_json(output/'plan.json',plan)
    with exploration_lock(output):
        used=paired.read(output/'execution.json')['active_elapsed_seconds'] if (output/'execution.json').exists() else paired.read(
            recovery/'execution.json')['active_elapsed_seconds']
        budget=full.EvaluationBudget(5400,used,output/'execution.json')
        try:
            outer=[]; folds=[]
            for fold,held in enumerate(preference.folds_for(tasks)):
                ids={t['task_id'] for t in held}
                training=[t for t in tasks if t['task_id'] not in ids]
                gate,inner=calibrate(training,budget)
                head=selective.fit_ensemble(training,False,budget)
                rows=preference.assess(held,lambda options:decide(head,options,gate))
                outer.extend(rows);folds.append(dict(fold=fold,gate=gate,inner=inner,heldout_ids=sorted(ids)))
                print('NESTED',fold,gate,preference.summary(outer),flush=True)
            metrics=preference.summary(outer)
            qualified=metrics['first_recovered']>=3 and metrics['first_lost']==0
            atomic_write_json(output/'fit.json',dict(status='completed',qualified=qualified,metrics=metrics,
                folds=folds,policies=outer))
            if not qualified:
                atomic_write_json(output/'report.json',dict(status='rejected',stage='nested_parent_cv',metrics=metrics,
                    cumulative_seconds=budget.elapsed()))
                return
            gate,final_calibration=calibrate(tasks,budget)
            head=selective.fit_ensemble(tasks,False,budget)
            torch.save(dict(weights=[m.state_dict() for m in head[0]],center=head[1],scale=head[2],gate=gate),output/'value.pt')
            baseline=full.by_index(paired.read(replay.BASE/'report.json')['episodes'])
            protocol=source['protocol']; path=Path(protocol['data'])
            data,manifest=DatasetGenerator.load(path),load_dataset_manifest(path)
            vehicle=VehicleConfig(**manifest['vehicle_model'])
            _,models,risk=collection.load_models(protocol)
            store=ExplorationStore(output,lambda:None,budget)
            with patch.object(selective,'describe_options',collection.candidate_options),patch.object(
                    selective,'decide',lambda value,options,_rich:decide(value,options,gate)):
                for index in plan['indices']:
                    def evaluate(_):
                        result,source_,mpc,_=selective.execute(index,data,manifest,vehicle,models,risk,protocol,
                            budget,selective.SelectiveSource,value=head)
                        row={k:getattr(result,k) for k in ('success','collision','failure','steps','final_pos_err','final_yaw_err')}
                        row.update(meta=baseline[index]['meta'],portfolio_counts=dict(source_.counts),
                            selection_ms=source_.call_ms,intervention=source_.intervention,mpc_search=dict(mpc.search_counts))
                        if source_.intervention is None: assert all(row[k]==baseline[index][k] for k in full.OUTCOME_KEYS)
                        return row
                    store.execute(f'screen-{index}',evaluate)
            rows=[verify_unit(output/'units'/f'screen-{i}')[0] for i in plan['indices']]
            report=full.outcome_report(baseline,rows,plan['indices'])
            atomic_write_json(output/'report.json',dict(status='completed',metrics=metrics,gate=gate,
                final_calibration=final_calibration,episodes=rows,**report,cumulative_seconds=budget.elapsed(),promoted=False))
        finally:
            budget.save();attribution.verify_hashes(hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exploration',type=Path,default=full.ROOT/'portfolio-selective-value-20261120')
    parser.add_argument('--recovery',type=Path,default=full.ROOT/'portfolio-recovery-witness-20261120')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.exploration,args.recovery)
