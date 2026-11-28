"""Prepare a separately authorized long hard-versus-soft future-label comparison."""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
from pathlib import Path
import shutil

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import candidate_sequence_study as stages
from experiments import candidate_future_rng as future
from experiments.neural_ab_workers import write
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_exploration_common import audit_units,compare_execution
from experiments.shared_selection_calibration import check_static_trace
from training import candidate_sequence_fit as inputs
from training import candidate_preference as preference
from training import robust_candidate_preference as fitting
from training.shared_planner_data import parent_partition
from sim import VehicleConfig


CONTRACT=Path('spec/robust_candidate_labels.md')
PRIMARY=Path('runs/verification/candidate-score-growth-20261125')
PROBE=Path('runs/verification/candidate-future-rng-20261125')


def source_reference(directory,audit_directory):
    row,_=storage.verify_unit(directory)
    proof,_=storage.verify_unit(audit_directory)
    sha=base.digest(directory/'completed.json')
    assert proof['verified'] and proof['completed_sha256']==sha
    return dict(directory=str(directory.resolve()),completed_sha256=sha,audit_directory=str(audit_directory.resolve()),
        audit_completed_sha256=base.digest(audit_directory/'completed.json'))


def prepare(root):
    torch.set_num_threads(1)
    assert not root.exists()
    parent=base.read(PRIMARY/'plan.json')
    source=Path(parent['source'])
    previous=base.read(PROBE/'report.json')
    assert previous['status']=='completed'
    root.mkdir()
    prep=root/'preparation'
    prep.mkdir()
    budget=base.old.RunBudget(prep,180,used=time.perf_counter()-PROCESS_STARTED)
    try:
        groups=inputs.load_fit_groups(source,budget)
        selected=fitting.first_middle(groups)
        assert len(selected)==64 and len({g['parent_id']for g in selected})==32
        assignment=stages.parent_folds(groups)
        for fold in range(4):
            training=[g for g in selected if assignment[g['parent_id']]!=fold]
            validation=[g for g in groups if assignment[g['parent_id']]==fold]
            assert len(training)==48 and len({g['parent_id']for g in training})==24 and len(validation)==32
            _,_,labels,_=preference.pair_indices(training)
            assert bool((torch.bincount(labels,minlength=3)>0).all())
        source_plan=base.read(source/'plan.json')
        entries={e['index']:e for e in source_plan['B_parents']}
        probe_cases=base.read(PROBE/'cases.json')
        cases=[]
        for group in selected:
            budget.check()
            step=group['frame']['step']
            names=group['frame']['names']
            outcomes={o['head']:o for o in group['outcomes']}
            case=dict(case=len(cases),parent_id=group['parent_id'],step=step,threshold=step+10,
                entry=dict(entries[group['index']],partition='fit'),heads={n:n for n in names},
                source_units={n:str((source/'B/units'/outcomes[n]['key']).resolve())for n in names},
                seeds={str(rep):int(base.hashlib.sha256(f"future-mpc-v1|{group['parent_id']}|{step}|{rep}".encode()).hexdigest()[:8],16)for rep in (1,2)},
                reuse={})
            for probe_case in probe_cases:
                if probe_case['parent_id']!=case['parent_id'] or probe_case['step']!=step:continue
                for arm,name in probe_case['heads'].items():
                    if name not in names:continue
                    for repeat in (1,2):
                        assert probe_case['seeds'][str(repeat)]==case['seeds'][str(repeat)]
                        key=f"case-{probe_case['case']}-{arm}-future-{repeat}"
                        directory=PROBE/'measurements/units'/key
                        proof=PROBE/'measurements/audit/units'/key
                        row,_=storage.verify_unit(directory)
                        future.validate_prefix(case,name,row)
                        case['reuse'][f'{name}|{repeat}']=source_reference(directory,proof)
            cases.append(case)
        labels_by_case={}
        for case,group in zip(cases,selected,strict=True):
            labels_by_case[case['case']]=set(preference.pair_indices([group])[2].tolist())
        coverage=set();preflight_cases=[]
        for needed in (0,2,1):
            if needed in coverage:continue
            chosen=next(c for c in cases if needed in labels_by_case[c['case']])
            if chosen['case']not in preflight_cases:preflight_cases.append(chosen['case'])
            coverage|=labels_by_case[chosen['case']]
        assert coverage=={0,1,2} and len(preflight_cases)<=3
        confirmation=base.read(Path('runs/verification/candidate-goal-heading-20261125/confirmation-entries.json'))
        assert len(confirmation)==12 and all(parent_partition(e['metadata']['task_id'])=='holdout'for e in confirmation)
        assert not Path('runs/verification/candidate-goal-heading-20261125/fresh-normal').exists()
        write(root/'cases.json',cases)
        shutil.copyfile(CONTRACT,root/'contract-snapshot.md')
        hashes=dict(parent['hashes'])
        paths=[Path(__file__),Path('experiments/robust_candidate_learning.py'),Path('training/robust_candidate_preference.py'),
            Path('tests/test_robust_candidate_preference.py'),Path('scripts/run_robust_candidate_labels.ps1'),
            Path('experiments/candidate_future_rng.py'),Path('experiments/preference_probability_audit.py'),
            PRIMARY/'plan.json',PROBE/'report.json',PROBE/'cases.json',root/'cases.json',root/'contract-snapshot.md',
            source/'B/bank.json',source/'B/independent-review.json',source/'acceptance-review.json',
            Path('runs/verification/candidate-goal-heading-20261125/confirmation-entries.json')]
        for case in cases:
            paths += [Path(n)/'completed.json'for n in case['source_units'].values()]
            for reference in case['reuse'].values():
                paths += [Path(reference[n])/'completed.json'for n in ('directory','audit_directory')]
        for path in list(paths):
            if path.suffix not in ('.py','.ps1'):continue
            target=root/'source-snapshot'/(path.relative_to(Path.cwd())if path.is_absolute()else path)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            paths.append(target)
        hashes.update({str(p.resolve()):base.digest(p)for p in paths})
        units=sum(2*len(c['heads'])for c in cases)
        reused=sum(len(c['reuse'])for c in cases)
        fit_entries=[dict(e,partition='fit')for e in source_plan['B_parents']if parent_partition(e['metadata']['task_id'])=='fit']
        assert len(fit_entries)==32
        plan=dict(parent,schema='robust-candidate-label-study-v1',source=str(source.resolve()),hashes=hashes,B_parents=fit_entries,
            cases=cases,parent_folds=assignment,B_confirmation=confirmation,preflight_cases=preflight_cases,
            seconds=21600,preflight_seconds=min(900,2400-previous['additional_combined_seconds']-60),
            carried_total_seconds=previous['total_activity_upper_bound']+60,
            carried_additional_seconds=previous['additional_combined_seconds']+60,
            planned_units=units,reused_units=reused,new_units=units-reused,fit_parents=32,fit_queries=64,
            unique_variable='hard_seed0_vs_empirical_three_paired_futures',formal_requires_specific_authorization=True)
        write(root/'plan.json',plan)
        write(root/'readiness.json',dict(status='prepared_not_preflighted',plan_sha256=base.digest(root/'plan.json'),formal_started=False))
        print(f"PREPARED 32 parents /64 queries; {units} futures, {reused} reused; preflight cases={preflight_cases}",flush=True)
    finally:budget.save()


def verify_plan(root):
    plan=base.read(root/'plan.json')
    assert plan['schema']=='robust-candidate-label-study-v1'
    assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
    return plan


def collect(root,plan,budget,verify,*,preflight):
    cases=[c for c in plan['cases']if not preflight or c['case']in plan['preflight_cases']]
    actors,vehicle=base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
    directory=root/'B'
    directory.mkdir(exist_ok=True)
    new_items=[];records=[]
    with storage.exploration_lock(directory):
        store=storage.ExplorationStore(directory,verify,budget)
        for case in cases:
            record=dict(parent_id=case['parent_id'],step=case['step'],seeds=case['seeds'],units={'1':{},'2':{}})
            for repeat in (1,2):
                for name in case['heads']:
                    budget.check()
                    reused=case['reuse'].get(f'{name}|{repeat}')
                    if reused:
                        row,_=storage.verify_unit(Path(reused['directory']))
                        future.validate_prefix(case,name,row)
                        assert row['future_rng']['seed']==case['seeds'][str(repeat)]
                        record['units'][str(repeat)][name]=reused
                        continue
                    key=f"parent-{case['entry']['index']}-q{case['step']}-{name}-future-{repeat}"
                    row,_=store.execute(key,lambda _,case=case,name=name,repeat=repeat:future.execute(case,name,repeat,actors,vehicle,budget))
                    assert row['intervention']['forced_head']==name and row['future_rng']['seed']==case['seeds'][str(repeat)]
                    reference=dict(directory=str((directory/'units'/key).resolve()),completed_sha256=base.digest(directory/'units'/key/'completed.json'),
                        audit_directory=str((directory/'audit/units'/key).resolve()))
                    record['units'][str(repeat)][name]=reference
                    new_items.append(dict(key=key,case=case,head=name,repeat=repeat))
            records.append(record)
            write(directory/'progress.json',dict(completed_queries=len(records),queries=len(cases),new_units=len(new_items)))
    def audit(item,row):
        check_static_trace(item['case']['entry'],row,vehicle)
        future.validate_prefix(item['case'],item['head'],row)
        replay=future.execute(item['case'],item['head'],item['repeat'],actors,vehicle,budget)
        compare_execution(row,replay,('frames','intervention','decisions','future_rng','success','collision','steps'))
    audit_units(root,directory,budget,verify,new_items,audit,preflight=preflight)
    for record in records:
        for refs in record['units'].values():
            for reference in refs.values():
                proof=Path(reference['audit_directory'])
                reference['audit_completed_sha256']=base.digest(proof/'completed.json')
                source_reference(Path(reference['directory']),proof)
    bank=dict(schema='robust-candidate-future-bank-v1',status='audited_subset'if preflight else 'audited',groups=records,
        queries=len(records),parent_count=len({r['parent_id']for r in records}),new_measured_audited=len(new_items),
        total_future_units=sum(len(refs)for r in records for refs in r['units'].values()),plan_sha256=base.digest(root/'plan.json'),
        trajectory_sha256=base.digest(base.POLICY))
    if not preflight:
        assert bank['queries']==64 and bank['parent_count']==32 and bank['total_future_units']==plan['planned_units']
    write(root/('bank-preflight.json'if preflight else 'bank.json'),bank)
    return bank


def preflight(root):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    plan=verify_plan(root)
    assert not (root/'preflight-start.json').exists()
    write(root/'preflight-start.json',dict(plan_sha256=base.digest(root/'plan.json')))
    prep=base.read(root/'preparation/execution.json')['active_elapsed_seconds']
    output=root/'preflight'
    output.mkdir()
    budget=base.old.RunBudget(output,plan['preflight_seconds'],used=prep+time.perf_counter()-PROCESS_STARTED)
    def verify():
        budget.check()
        if (root/'STOP').exists():raise RuntimeError('study STOP')
        assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
    try:
        with scheduler_lock():
            bank=collect(root,plan,budget,verify,preflight=True)
            from experiments import robust_candidate_learning as learning
            groups,_=learning.load_groups(root,budget,preflight=True)
            head=base.old.short.load_head(base.old.full.HEAD)
            _,hard_report=fitting.train(groups,head,budget,'hard',updates=10)
            model,soft_report=fitting.train(groups,head,budget,'soft',updates=10)
            torch.save(dict(state=model.state_dict(),purpose='smoke_only_not_candidate'),output/'smoke-only.pt')
            seconds_per_step=[]
            for record in bank['groups']:
                for refs in record['units'].values():
                    for reference in refs.values():
                        row,_=storage.verify_unit(Path(reference['directory']))
                        done=base.read(Path(reference['directory'])/'completed.json')
                        seconds_per_step.append(done['elapsed_seconds']/max(row['steps'],1))
            rate=float(base.np.quantile(seconds_per_step,.75))
            original_steps=sum(storage.verify_unit(Path(directory))[0]['steps']for c in plan['cases']for directory in c['source_units'].values())
            expected=budget.elapsed()+original_steps*4*rate*1.25+600
            conservative=budget.elapsed()+plan['new_units']*2*600*rate*1.5+600
            report=dict(status='verified',real_new_units=bank['new_measured_audited'],full_replays=bank['new_measured_audited'],
                rate_seconds_per_step=rate,expected_total_seconds=expected,full_600_conservative_seconds=conservative,
                limit_seconds=plan['seconds'],can_run=expected<plan['seconds'],hard_smoke=hard_report,soft_smoke=soft_report,
                additional_activity_upper_bound=plan['carried_additional_seconds']+budget.elapsed(),
                total_activity_upper_bound=plan['carried_total_seconds']+budget.elapsed())
            write(output/'report.json',report)
            verify()
            write(root/'readiness.json',dict(status='preflight_passed'if report['can_run']else 'needs_run_plan',formal_started=False,
                plan_sha256=base.digest(root/'plan.json'),preflight_sha256=base.digest(output/'report.json')))
    except BaseException as exc:
        write(root/'error.json',dict(type=type(exc).__name__,error=str(exc)))
        raise
    finally:budget.save()


def formal(root,authorized):
    assert authorized, 'specific user authorization or explicit user run required'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    plan=verify_plan(root)
    ready=base.read(root/'readiness.json')
    assert ready['status']=='preflight_passed' and ready['plan_sha256']==base.digest(root/'plan.json')
    assert not (root/'formal-start.json').exists(), 'no automatic rerun'
    with (root/'formal-start.json').open('x',encoding='utf-8')as stream:
        base.json.dump(dict(plan_sha256=base.digest(root/'plan.json'),operator='explicit_authorization_entry'),stream)
    write(root/'readiness.json',dict(ready,status='running',formal_started=True))
    used=base.read(root/'preflight/execution.json')['active_elapsed_seconds']+time.perf_counter()-PROCESS_STARTED
    budget=base.old.RunBudget(root,plan['seconds'],used=used)
    stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns)for n in plan['hashes']}
    def verify():
        budget.check()
        assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==v for n,v in stamps.items())
    try:
        with scheduler_lock():
            collect(root,plan,budget,verify,preflight=False)
            from experiments import robust_candidate_learning as learning
            result=learning.run(root,budget,verify)
        verify_plan(root)
        write(root/'pipeline-report.json',dict(status='completed',learning=result,candidate_adopted=False,
            active_elapsed_seconds=budget.elapsed(),carried_total_seconds=plan['carried_total_seconds'],
            total_activity_upper_bound=plan['carried_total_seconds']+budget.elapsed(),plan_sha256=base.digest(root/'plan.json')))
        write(root/'readiness.json',dict(ready,status='completed',formal_started=True))
    except BaseException as exc:
        write(root/'error.json',dict(type=type(exc).__name__,error=str(exc)))
        write(root/'readiness.json',dict(ready,status='failed',formal_started=True))
        raise
    finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','preflight','run','inspect'))
    parser.add_argument('--root',type=Path,default=Path('runs/verification/robust-candidate-labels-20261125'))
    parser.add_argument('--authorized',action='store_true')
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.root)
    elif args.mode=='preflight':preflight(args.root)
    elif args.mode=='run':formal(args.root,args.authorized)
    else:
        plan=verify_plan(args.root)
        print(base.json.dumps(dict(readiness=base.read(args.root/'readiness.json'),planned_units=plan['planned_units'],
            new_units=plan['new_units'],reused_units=plan['reused_units'],fit_parents=32,fit_queries=64,formal_started=(args.root/'formal-start.json').exists()),ensure_ascii=False))
