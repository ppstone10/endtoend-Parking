"""Two fit-example diagnostics of labels under a delayed MPC random-stream change."""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import shared_selection_cache as cache
from experiments.shared_selection_calibration import check_static_trace
from experiments.neural_ab_workers import write
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_exploration_common import audit_units,compare_execution
from experiments.candidate_score_growth_learning import load_partition
from experiments.preference_correction_confirmation import training_weights
from experiments.preference_probability_audit import CorrectedPreference
from experiments.preference_nonlinear_fusion import reload_model
from training import candidate_preference as preference
from sim import VehicleConfig


ORIGINAL_NEXT=cache.CachedTrainingSource.next_trajectory
CONTRACT=Path('spec/candidate_future_rng.md')


def delayed_reseed(original,threshold,seed):
    def next_trajectory(source,state):
        step=source.mpc.search_counts['solves']
        if step>=threshold and not getattr(source,'_future_rng_applied',False):
            source.mpc._rng=np.random.default_rng(seed)
            source._future_rng_applied=True
            source._future_rng_step=int(step)
        return original(source,state)
    return next_trajectory


def pair_label(original,alternate):
    return ('harm','tie','gain')[1+int(alternate['success'])-int(original['success'])]


def prepare(primary,fusion,prior,output):
    torch.set_num_threads(1)
    assert not output.exists()
    main=base.read(primary/'plan.json')
    assert base.read(prior/'report.json')['status']=='quality_rejected'
    output.mkdir()
    preparation=output/'preparation'
    preparation.mkdir()
    budget=base.old.RunBudget(preparation,180,used=time.perf_counter()-PROCESS_STARTED)
    try:
        banks=[Path(main['source']),primary/'shard-1',primary/'shard-2']
        groups=[dict(g,source_bank=str(b.resolve()))for b in banks for g in load_partition(b,'fit',budget)]
        assignment=base.read(primary/'learning/parent-folds.json')
        training=[g for g in groups if assignment[g['parent_id']]!=0]
        validation=sorted((g for g in groups if assignment[g['parent_id']]==0),key=lambda g:(g['parent_id'],g['frame']['step']))
        weights,_=training_weights(training)
        score=CorrectedPreference(reload_model(fusion/'fold-0.pt'),weights).eval()
        assert preference.metrics(score,validation)==base.read(fusion/'completed-fold-review.json')['metrics']
        cases=[]
        for kind in ('recovered','introduced'):
            for group in validation:
                budget.check()
                outcomes={o['head']:o for o in group['outcomes']}
                original=group['frame']['selected']
                alternate=score.choose(group)
                eligible=(not outcomes[original]['success'] and outcomes[alternate]['success'] if kind=='recovered'
                    else not outcomes[original]['collision'] and outcomes[alternate]['collision'])
                if not eligible:continue
                source=Path(group['source_bank'])
                entry=next(e for e in base.read(source/'plan.json')['B_parents']if e['index']==group['index'])
                query=group['frame']['step']
                seeds={str(rep):int(base.hashlib.sha256(f"future-mpc-v1|{group['parent_id']}|{query}|{rep}".encode()).hexdigest()[:8],16)for rep in (1,2)}
                units={arm:str((source/'B/units'/outcomes[name]['key']).resolve())for arm,name in (('original',original),('alternate',alternate))}
                cases.append(dict(case=len(cases),kind=kind,parent_id=group['parent_id'],step=query,threshold=query+10,
                    source_bank=str(source),entry=dict(entry,partition='fit'),heads=dict(original=original,alternate=alternate),
                    seeds=seeds,source_units=units))
                break
        assert len(cases)==2 and len({c['parent_id']for c in cases})==2
        write(output/'cases.json',cases)
        shutil.copyfile(CONTRACT,output/'contract-registration.md')
        paths=[Path(__file__),Path('tests/test_candidate_future_rng.py'),fusion/'fold-0.pt',fusion/'completed-fold-review.json',
            primary/'plan.json',primary/'learning/parent-folds.json',prior/'report.json',output/'cases.json',output/'contract-registration.md',
            Path('experiments/preference_nonlinear_fusion.py'),Path('experiments/preference_probability_audit.py'),
            Path('experiments/preference_correction_confirmation.py')]
        paths += [Path(u)/'completed.json'for c in cases for u in c['source_units'].values()]
        for path in list(paths):
            if path.suffix!='.py':continue
            target=output/'source-snapshot'/(path.relative_to(Path.cwd())if path.is_absolute()else path)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            paths.append(target)
        write(output/'registration.json',dict(schema='candidate-future-rng-registration-v1',
            main_plan_sha256=base.digest(primary/'plan.json'),hashes={str(p.resolve()):base.digest(p)for p in paths},
            cases=2,new_units=8,full_replays=8,training=False,control_executed=False))
    finally:budget.save()


def execute(case,arm,repeat,actors,vehicle,budget):
    observed={}
    def factory(*args,**kwargs):
        source=cache.CachedTrainingSource(*args,target_step=case['step'],forced_head=case['heads'][arm],**kwargs)
        observed['source']=source
        return source
    seed=case['seeds'][str(repeat)]
    with patch.object(cache.CachedTrainingSource,'next_trajectory',delayed_reseed(ORIGINAL_NEXT,case['threshold'],seed)), \
            patch.object(base,'RecordedPortfolio',factory):
        row=base.execute_episode(case['entry'],'B',0,actors,vehicle,budget,600)
    source=observed['source']
    row.update(frames=source.frames,intervention=source.intervention,partition='fit',timing_valid=False,
        input_cache={case['step']:source.input_cache[case['step']]},future_rng=dict(seed=seed,
            applied=getattr(source,'_future_rng_applied',False),step=getattr(source,'_future_rng_step',None)))
    cache.verify_cache(row)
    validate_prefix(case,arm,row)
    return row


def validate_prefix(case,arm,row):
    original,_=storage.verify_unit(Path(case['source_units'][arm]))
    assert row['frames'][0]==original['frames'][0]
    actual=row['input_cache'][case['step']]
    expected=original['input_cache'][case['step']]
    assert actual.keys()==expected.keys()
    for key,value in actual.items():
        if isinstance(value,(np.ndarray,torch.Tensor,list,tuple)):
            np.testing.assert_array_equal(np.asarray(value),np.asarray(expected[key]))
        else:assert value==expected[key]
    if row['future_rng']['applied']:
        step=row['future_rng']['step']
        assert step>=case['threshold'] and original['steps']>=step
        np.testing.assert_array_equal(row['states'][:step+1],original['states'][:step+1])
        np.testing.assert_array_equal(row['commands'][:step],original['commands'][:step])
    else:compare_execution(row,original,('frames','intervention','decisions','success','collision','steps'))


def run(primary,prior,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    assert not (output/'run-start.json').exists()
    registration=base.read(output/'registration.json')
    assert registration['main_plan_sha256']==base.digest(primary/'plan.json')
    assert all(base.digest(n)==sha for n,sha in registration['hashes'].items())
    previous=base.read(prior/'report.json')
    carried=previous['additional_combined_seconds']+60
    total_carried=previous['total_activity_upper_bound']+60
    limit=min(900,2400-carried,32400-total_carried)
    write(output/'run-start.json',dict(registration_sha256=base.digest(output/'registration.json')))
    if limit<120:
        write(output/'report.json',dict(status='needs_run_plan',reason='remaining_cumulative_budget',candidate_adopted=False))
        return
    used=base.read(output/'preparation/execution.json')['active_elapsed_seconds']+time.perf_counter()-PROCESS_STARTED
    budget=base.old.RunBudget(output,limit,used=used)
    with scheduler_lock():
        main=base.read(primary/'plan.json')
        hashes={**main['hashes'],**registration['hashes'],str((prior/'report.json').resolve()):base.digest(prior/'report.json'),
            str((output/'registration.json').resolve()):base.digest(output/'registration.json')}
        cases=base.read(output/'cases.json')
        plan=dict(main,schema='candidate-future-rng-study-v1',hashes=hashes,cases=cases,seconds=limit,
            carried_additional_seconds=carried,carried_total_seconds=total_carried)
        write(output/'plan.json',plan)
        stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns)for n in hashes}
        def verify():
            budget.check()
            assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==v for n,v in stamps.items())
        actors,vehicle=base.Models(main['protocol']),VehicleConfig(**main['vehicle'])
        directory=output/'measurements'
        directory.mkdir()
        items=[]
        def audit(item,row):
            check_static_trace(item['case']['entry'],row,vehicle)
            replay=execute(item['case'],item['arm'],item['repeat'],actors,vehicle,budget)
            compare_execution(row,replay,('frames','intervention','decisions','future_rng','success','collision','steps'))
        try:
            with storage.exploration_lock(directory):
                store=storage.ExplorationStore(directory,verify,budget)
                for case in cases:
                    for repeat in (1,2):
                        for arm in ('original','alternate'):
                            key=f"case-{case['case']}-{arm}-future-{repeat}"
                            row,_=store.execute(key,lambda _,case=case,repeat=repeat,arm=arm:execute(case,arm,repeat,actors,vehicle,budget))
                            item=dict(key=key,case=case,repeat=repeat,arm=arm)
                            items.append(item)
                            write(directory/'progress.json',dict(completed=len(items),count=8))
                            if len(items)==1:
                                audit_units(output,directory,budget,verify,items,audit,preflight=True)
                                unit=base.read(directory/'units'/key/'completed.json')
                                estimate=budget.elapsed()+unit['elapsed_seconds']/max(row['steps'],1)*600*14*1.5+120
                                write(output/'preflight.json',dict(expected_total_seconds=estimate,limit_seconds=limit,remaining_execution_replay_units=14))
                                if estimate>=limit:
                                    write(output/'report.json',dict(status='needs_run_plan',reason='preflight_time_estimate',candidate_adopted=False))
                                    return
            audit_units(output,directory,budget,verify,items,audit,preflight=False)
            results=[]
            for case in cases:
                rows={0:{arm:storage.verify_unit(Path(path))[0]for arm,path in case['source_units'].items()}}
                for repeat in (1,2):
                    rows[repeat]={arm:storage.verify_unit(directory/'units'/f"case-{case['case']}-{arm}-future-{repeat}")[0]for arm in ('original','alternate')}
                labels={rep:pair_label(pair['original'],pair['alternate'])for rep,pair in rows.items()}
                outcomes={rep:{arm:{k:row[k]for k in ('success','collision','steps')}for arm,row in pair.items()}for rep,pair in rows.items()}
                results.append(dict(case=case['case'],parent_id=case['parent_id'],kind=case['kind'],step=case['step'],
                    labels=labels,label_changed=len(set(labels.values()))>1,outcomes=outcomes,
                    success_flips={arm:len({pair[arm]['success']for pair in rows.values()})>1 for arm in ('original','alternate')}))
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            write(output/'report.json',dict(status='completed',cases=results,new_units=8,full_replays=8,
                candidate_adopted=False,training=False,stage_breakthrough=False,formal_performance_evidence=False,
                additional_combined_seconds=carried+budget.elapsed(),total_activity_upper_bound=total_carried+budget.elapsed(),
                limits='Two selected fit examples; changed future RNG protocol, not independent physical tasks or a proof of the cause of all CV errors.'))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','run'))
    parser.add_argument('--primary',type=Path,default=Path('runs/verification/candidate-score-growth-20261125'))
    parser.add_argument('--fusion',type=Path,default=Path('runs/verification/preference-nonlinear-fusion-20261125-v2'))
    parser.add_argument('--prior',type=Path,default=Path('runs/verification/candidate-goal-heading-20261125'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/candidate-future-rng-20261125'))
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.primary,args.fusion,args.prior,args.output)
    else:run(args.primary,args.prior,args.output)
