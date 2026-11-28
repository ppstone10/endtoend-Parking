"""Preregistered 32/64/96 layout learning curve and gated closed-loop confirmation."""
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write
from experiments import candidate_preference_execution as runtime
from experiments import candidate_sequence_study as stages
from experiments.rolling_score_execution import closed_loop_metrics
from training import candidate_sequence_fit as inputs
from training import candidate_preference as preference
from training.candidate_sequence_inputs import candidate_sequence
from training.shared_planner_data import parent_partition
from sim import VehicleConfig


def load_partition(source,partition,budget):
    bank=base.read(source/'B/bank.json')
    audit=base.read(source/'B/independent-review.json')
    completion=base.read(source/'completion.json')
    assert bank['status']==completion['status']=='audited' and audit['status']=='verified'
    assert bank['count']==audit['count']==completion['units']
    assert base.digest(source/'B/bank.json')==audit['bank_sha256']==completion['bank_sha256']
    evidence={r['key']:r for r in audit['units']}
    plan=base.read(source/'plan.json')
    groups=[]
    for group in bank['groups']:
        if group['partition']!=partition:continue
        budget.check()
        assert parent_partition(group['parent_id'])==partition
        directory=source/'B/units'/group['input_cache_unit']
        assert evidence[group['input_cache_unit']]['completed_sha256']==base.digest(directory/'completed.json')
        row,_=storage.verify_unit(directory)
        assert row['frames'][0]==group['frame']
        inputs.old.cache.verify_cache(row)
        cache=row['input_cache'][group['frame']['step']]
        sequence=torch.stack([candidate_sequence(group['frame']['candidates'][name]['points'],
            group['frame']['candidates'][name]['dt'],cache['state'],cache['global_goal'],cache['bev'],cache['extent'],
            plan['vehicle']['length'],plan['vehicle']['width']) for name in group['frame']['names']])
        groups.append(dict(group,context=cache['student_context'],sequence=sequence,
            sequence_sha256=base.trajectory_digest(sequence.numpy())))
    return groups


def stratified_folds(groups):
    if any(g['partition']!='fit' for g in groups):raise ValueError('fit-only CV')
    scenes={}
    for parent in sorted({g['parent_id'] for g in groups}):scenes.setdefault(parent.split('-')[0],[]).append(parent)
    if len(scenes)!=2 or any(len(p)%4 or len(p)<4 for p in scenes.values()):raise ValueError('four folds require scene-balanced parents')
    assignment={}
    for parents in scenes.values():
        ordered=sorted(parents,key=lambda p:base.hashlib.sha256(('candidate-growth-cv-v1|'+p).encode()).hexdigest())
        assignment.update({parent:i%4 for i,parent in enumerate(ordered)})
    return assignment


def save_preference(path,model,parents,banks):
    torch.save(dict(schema='candidate-preference-growth-v1',state=model.state_dict(),
        fit_parent_ids=sorted(parents),source_banks_sha256=[base.digest(p/'B/bank.json') for p in banks],
        trajectory_sha256=base.digest(base.POLICY)),path)


def run_learning(root,plan,budget):
    output=root/'learning'
    output.mkdir(exist_ok=False)
    banks=[Path(plan['source']),root/'shard-1',root/'shard-2']
    bindings={str((p/name).resolve()):base.digest(p/name) for p in banks
        for name in ('plan.json','B/bank.json','B/independent-review.json','completion.json')}
    write(output/'inputs.json',bindings)
    stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in {*plan['hashes'],*bindings}}
    def verify():
        budget.check()
        assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==s for n,s in stamps.items()),'frozen input drift'
    datasets=[load_partition(p,'fit',budget) for p in banks]
    sets=[datasets[0],datasets[0]+datasets[1],datasets[0]+datasets[1]+datasets[2]]
    for size,groups in zip((32,64,96),sets,strict=True):
        assert len({g['parent_id'] for g in groups})==size
    all_new={e['metadata']['task_id'] for e in plan['B_parents']}
    assert {p for b in banks[1:] for p in base.read(b/'B/bank.json')['parents']}==all_new
    assignment=stratified_folds(sets[2])
    write(output/'parent-folds.json',assignment)
    old_head=base.old.short.load_head(base.old.full.HEAD)
    folds=[]
    for fold in range(4):
        training=[g for g in sets[2] if assignment[g['parent_id']]!=fold]
        validation=[g for g in sets[2] if assignment[g['parent_id']]==fold]
        train_ids,val_ids={g['parent_id'] for g in training},{g['parent_id'] for g in validation}
        assert len(train_ids)==72 and len(val_ids)==24 and not train_ids&val_ids
        model,training_report=preference.train(training,old_head,budget)
        path=output/f'cv-fold-{fold}.pt'
        save_preference(path,model,train_ids,banks)
        metrics=preference.metrics(model,validation)
        folds.append(dict(fold=fold,train_parent_ids=sorted(train_ids),validation_parent_ids=sorted(val_ids),
            training=training_report,metrics=metrics,checkpoint_sha256=base.digest(path)))
        verify()
        write(output/'cv-progress.json',dict(completed_folds=len(folds),folds=4))
        print(f"GROWTH CV {fold}: {metrics['arrived']}/{metrics['collision']} new_hits={metrics['introduced']}",flush=True)
    cv=stages.aggregate([f['metrics'] for f in folds])
    baseline=inputs.old.selection_metrics(None,sets[2])
    cv_passed=(cv['arrived']>=baseline['arrived']+8 and not cv['introduced_parent_ids']
        and len(cv['recovered_parent_ids'])>=4 and all(v['arrived']>=v['old_arrived'] and v['collision']<=v['old_collision'] for v in cv['scenes'].values()))
    models,training_reports={},{}
    for size,groups in zip((32,64,96),sets,strict=True):
        model,report=preference.train(groups,old_head,budget)
        path=output/f'size-{size}.pt'
        parents={g['parent_id'] for g in groups}
        save_preference(path,model,parents,banks[:1 if size==32 else 2 if size==64 else 3])
        report.update(checkpoint_sha256=base.digest(path))
        models[size],training_reports[size]=model,report
        verify()
    # Choice and all three checkpoints are immutable before any new holdout metric is read.
    write(output/'selection.json',dict(candidate_size=96,cv_eligible=cv_passed,cv=cv,baseline=baseline,
        cv_folds=folds,training=training_reports,selection='preregistered_size_96_only'))
    held=load_partition(banks[1],'holdout',budget)+load_partition(banks[2],'holdout',budget)
    held_ids={g['parent_id'] for g in held}
    assert len(held_ids)==16 and not held_ids&set(assignment)
    assert not held_ids&{e['metadata']['task_id'] for e in plan['B_independent']}
    original_held=inputs.old.selection_metrics(None,held)
    learning_curve={size:preference.metrics(model,held) for size,model in models.items()}
    blind_passed=cv_passed and inputs.old.screen_passed(learning_curve[96],original_held)
    write(output/'holdout-review.json',dict(status='passed' if blind_passed else 'quality_rejected',
        original=original_held,learning_curve=learning_curve,selected_size=96,cv_eligible=cv_passed,
        selection_sha256=base.digest(output/'selection.json'),holdout_parent_ids=sorted(held_ids),no_runner_up_promotion=True))
    closure,independent=None,None
    if blind_passed:
        actors,vehicle=base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
        entries=[dict(e,baseline_source=plan['source']) for e in plan['old_parents']]
        for shard in (1,2):
            entries += [dict(e,baseline_source=str((root/f'shard-{shard}').resolve())) for e in base.read(root/f'shard-{shard}/plan.json')['B_parents']]
        closure=normal_confirmation(root,entries,models[96],actors,vehicle,budget,held_ids,verify)
        if closure['status']=='passed':
            # Reuse the audited conditional evaluator; only the execution source changes.
            with patch.object(stages,'execution',runtime):
                independent=stages.evaluate(Path(plan['source']),root,plan,plan['B_independent'],
                    models[96],actors,vehicle,budget,verify,'independent')
    verify_bindings(bindings)
    report=dict(status='completed',cv_passed=cv_passed,blind_passed=blind_passed,
        closure=closure,independent=independent,holdout_consumed=True,candidate_adopted=False)
    write(output/'report.json',report)
    return report


def verify_bindings(bindings):
    assert all(base.digest(n)==sha for n,sha in bindings.items()),'learning inputs changed'


def normal_confirmation(root,entries,score,actors,vehicle,budget,fresh_holdout,verify):
    from experiments.neural_exploration_common import audit_units
    directory=root/'closure'
    directory.mkdir()
    rows,items=[],[]
    assert len(entries)==len({e['metadata']['task_id'] for e in entries})==120
    with storage.exploration_lock(directory):
        store=storage.ExplorationStore(directory,verify,budget)
        for entry in entries:
            old,_=storage.verify_unit(Path(entry['baseline_source'])/'B/units'/f"parent-{entry['index']}-baseline")
            key=f"parent-{entry['index']}-new"
            row,_=store.execute(key,lambda _,entry=entry:runtime.execute(entry,actors,vehicle,budget,score))
            for arm,value in (('old',old),('new',row)):
                rows.append(dict(parent_id=value['parent_id'],scene=value['scene'],arm=arm,success=value['success'],collision=value['collision']))
            items.append(dict(key=key,entry=entry))
            write(directory/'progress.json',dict(completed_parents=len(items),parents=120))
    audit_units(root,directory,budget,verify,items,
        lambda item,row:runtime.audit(item['entry'],row,actors,vehicle,budget,score),preflight=False)
    all_metrics=closed_loop_metrics(rows)
    fresh_metrics=closed_loop_metrics([r for r in rows if r['parent_id'] in fresh_holdout])
    passed=all_metrics['passed'] and fresh_metrics['passed'] and len(all_metrics['gains'])-len(all_metrics['losses'])>=4
    report=dict(status='passed' if passed else 'quality_rejected',rows=rows,all=all_metrics,fresh_holdout=fresh_metrics,
        new_units=120,full_replays=120,baseline_reused_from_audited_banks=True)
    write(directory/'report.json',report)
    return report
