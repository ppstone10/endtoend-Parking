"""A后续停稳证据与B首轮候选诊断；独立短测，不修改原泊车策略。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.shared_planner_benefit_io import bounded_atomic_writer
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.shared_planner_bank import engine_arguments
from interfaces import ControlCmd, VehicleState
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


SCHEMA = 'neural-ab-tracks-v1'
SOURCE = Path('runs/verification/shared-planner-benefit-20261123')
write = bounded_atomic_writer(atomic_write_json)


def stopped_samples(states, goal, tol_pos, tol_yaw, threshold):
    """诊断档位：位姿与线/角速度共同满足，不把它设为新的正式门槛。"""
    values = np.asarray(states)
    yaw = np.arctan2(np.sin(values[:, 2] - goal[2]), np.cos(values[:, 2] - goal[2]))
    return ((np.linalg.norm(values[:, :2] - np.asarray(goal[:2]), axis=1) < tol_pos)
            & (np.abs(yaw) < tol_yaw) & (np.abs(values[:, 3]) <= threshold)
            & (np.abs(values[:, 4]) <= threshold))


def select_probes(rows):
    paired = {(r['scope'], r['index'], r['seed'], r['arm']): r for r in rows}
    selected, used = [], set()
    for scope in ('development', 'fresh'):
        candidates = sorted((r for r in rows if r['arm'] == 'B' and r['scope'] == scope
            and r['scene'].startswith('S8_') and r['collision']), key=lambda r: (r['index'], r['seed']))
        count = 0
        for r in candidates:
            a = paired[(scope, r['index'], r['seed'], 'A')]
            if a['success'] and r['parent_id'] not in used:
                selected.append(r); used.add(r['parent_id']); count += 1
            if count == 2:
                break
        if count != 2:
            raise ValueError('每个范围至少需要2个不同S8退化父任务')
    for scene in ('S1_', 'S2_'):
        choices = sorted((r for r in rows if r['arm'] == 'B' and r['scope'] == 'development'
            and r['scene'].startswith(scene) and r['success']), key=lambda r: (r['index'], r['seed']))
        selected.append(choices[0])
    return selected


class FirstHeadSource(base.RecordedPortfolio):
    """同一次NN输出只替换首轮选择，随后完整恢复原B选择和上一参考逻辑。"""
    def __init__(self, *args, forced_head, **kwargs):
        super().__init__(*args, **kwargs)
        self.forced_head = forced_head
        self.injected = False
        self.intervention = None

    def next_trajectory(self, state):
        original, elapsed = super().next_trajectory(state)
        if self.injected:
            return original, elapsed
        if self.mpc.search_counts.get('solves', 0) != 0 or self.paths is None:
            raise ValueError('只允许第0步同次共享NN候选替换')
        name = self.forced_head
        selected = self.paths[name]
        query = self.decisions[-1]
        before = query['selected']
        self.counts[before] -= 1
        if not self.counts[before]:
            del self.counts[before]
        self.counts[name] += 1
        self.used_previous = False
        query['selected'] = name
        query['global_sha256'] = base.trajectory_digest(selected.points)
        self.intervention = dict(step=0, original_head=before, forced_head=name,
            original_sha256=base.trajectory_digest(original.points), forced_sha256=query['global_sha256'],
            candidate_sha256={k: base.trajectory_digest(v.points) for k, v in self.paths.items()},
            changed=query['global_sha256'] != base.trajectory_digest(original.points))
        self.injected = True
        return selected, elapsed


def record_key(item):
    return f"{item['track'].lower()}-{item['scope']}-{item['index']}-s{item['seed']}-{item['variant']}"


def existing_row(entry, seed, arm):
    restored = storage.verify_unit(SOURCE / 'units' / base.key_for(entry, seed, arm))
    if restored is None:
        raise ValueError('源测评缺少已完成单元')
    return restored[0]


def audit_source_and_export(output):
    """复用已完成A930回合，末速度是描述性指标，记录已被位姿终止截尾。"""
    plan, report, review = (base.read(SOURCE / n) for n in ('plan.json', 'report.json', 'independent-review.json'))
    if report['status'] != 'completed' or review['status'] != 'verified' or review['report_sha256'] != base.digest(SOURCE / 'report.json'):
        raise ValueError('需要已核验三臂完整源数据')
    for name, sha in plan['hashes'].items():
        if Path(name).suffix in ('.pt', '.npz') and base.digest(name) != sha:
            raise ValueError(f'原评估模型或数据版本已变化：{name}')
    mapping = {(t['scope'], t['index']): t for t in plan['tasks']}
    velocities = []
    counts = {'development': {}, 'fresh': {}}
    for row in report['episodes']:
        if row['arm'] != 'A':
            continue
        entry = mapping[(row['scope'], row['index'])]
        original = existing_row(entry, row['seed'], 'A')
        if base.public(original) != row:
            raise ValueError('A原始单元与源报告不同')
        group = counts[row['scope']].setdefault(row['scene'], dict(count=0, success=0, collision=0))
        group['count'] += 1; group['success'] += int(row['success']); group['collision'] += int(row['collision'])
        if row['success']:
            velocities.append(dict(parent_id=row['parent_id'], scope=row['scope'], index=row['index'], seed=row['seed'],
                                   v=float(original['states'][-1, 3]), omega=float(original['states'][-1, 4])))
    if sum(g['count'] for groups in counts.values() for g in groups.values()) != 930:
        raise ValueError('A完整证据分母必须为930')
    levels = {str(t): sum(abs(v['v']) <= t and abs(v['omega']) <= t for v in velocities) for t in (.01, .05, .1)}
    checkpoint_paths = [Path(plan['protocol']['checkpoint']), Path(base.old.short.MODELS['continued']),
                        Path(base.old.short.MODELS['no_position']), Path(base.old.full.HEAD)]
    weights = {str(p.resolve()): base.digest(p) for p in checkpoint_paths}
    for p, sha in weights.items():
        if plan['hashes'].get(p) != sha:
            raise ValueError('A权重与原测评版本不符')
    bundle = dict(schema='neural-multimodel-A-research-v1', role='main_research_line',
        arm_names=list(base.NAMES), trajectory_networks=3, reflection_reuses_position=True,
        checkpoint_sha256=weights, model_config=plan['protocol']['model_config'], vehicle=plan['vehicle'],
        runtime=dict(controller='NominalPreviewMPC', dt=.1, horizon=10, replan_every=10, max_steps=600,
                     trigger=.65, gap=.35, previous_reference=True, sensor_only=True, online_search_planner=False),
        evidence=dict(source=str(SOURCE), report_sha256=base.digest(SOURCE / 'report.json'),
                      independent_review_sha256=base.digest(SOURCE / 'independent-review.json'), episodes=930),
        overall_pose_metrics_pass=True, all_region_targets_pass=False, production_default_changed=False)
    write(output / 'A-runtime-manifest.json', bundle)
    summary = dict(status='verified_existing_evidence', episodes=930, pose_successes=len(velocities), by_scene=counts,
        terminal_velocity_quantiles={name: np.quantile(np.abs([v[name] for v in velocities]), [0,.5,.95,1]).tolist() for name in ('v','omega')},
        terminal_low_speed_diagnostic_counts=levels, terminal_states=velocities,
        sustained_stop_status='not_observed_after_first_pose_arrival', official_stop_threshold_established=False,
        next_gates=['sustained_stop_verification','dynamic_obstacle_validation','final_candidate_freeze','S9_once_only_generalization','spot_selection_and_paper_matrix'],
        S9_test_read=False, T5_dynamic_events_previously_applied=False)
    write(output / 'A-readiness.json', summary)
    return plan, report, mapping


def init(output, preflight=False, seconds=1500):
    output = Path(output)
    if preflight and seconds > 180 or not 0 < seconds <= 1500:
        raise ValueError('累计短测预算超限')
    output.mkdir(parents=True, exist_ok=False)
    old_plan, report, mapping = audit_source_and_export(output)
    probes = select_probes(report['episodes'])
    tails = []
    for prefix in ('S1_', 'S4_', 'S8_'):
        tails.append(next(r for r in report['episodes'] if r['arm'] == 'A' and r['scope'] == 'development'
                          and r['scene'].startswith(prefix) and r['success']))
    if preflight:
        probes, tails = [probes[-2]], tails[:1]
    work = []
    for r in probes:
        for variant in ('baseline', *base.NAMES):
            work.append(dict(track='B', scope=r['scope'], index=r['index'], seed=r['seed'],
                parent_id=r['parent_id'], variant=variant, entry=mapping[(r['scope'], r['index'])], max_steps=20 if preflight else 600))
    for r in tails:
        work.append(dict(track='A', scope=r['scope'], index=r['index'], seed=r['seed'], parent_id=r['parent_id'],
            variant='natural-tail', entry=mapping[(r['scope'], r['index'])], max_steps=600))
    hashes = {str(Path(p).resolve()): base.digest(p) for p in old_plan['hashes'] if Path(p).suffix not in ('.md','.ps1')}
    for name in (str(Path(__file__).resolve()), 'experiments/shared_planner_benefit_io.py',
                 'spec/neural_ab_tracks.md', 'scripts/run_neural_ab_tracks.ps1', str(SOURCE / 'plan.json'),
                 str(SOURCE / 'report.json'), str(SOURCE / 'independent-review.json')):
        hashes[str(Path(name).resolve())] = base.digest(name)
    plan = dict(schema=SCHEMA, source=str(SOURCE.resolve()), source_report_sha256=base.digest(SOURCE / 'report.json'),
        source_protocol=old_plan['protocol'], vehicle=old_plan['vehicle'], work=work, units=len(work),
        preflight=preflight, seconds=seconds, tail_steps=20, hashes=hashes, torch_version=str(torch.__version__),
        diagnostic_only=True, no_training=True, S9_test_read=False)
    write(output / 'plan.json', plan)
    for name, sha in hashes.items():
        p = Path(name)
        if p.suffix in ('.py','.md','.ps1') and p.is_relative_to(Path.cwd()):
            target = output / 'source-snapshot' / p.relative_to(Path.cwd())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
    print(dict(status='prepared', units=len(work), preflight=preflight), flush=True)


def execute(item, models, vehicle, budget, tail_steps):
    observed = {}
    def factory(*args, **kwargs):
        if item['track'] == 'B' and item['variant'] != 'baseline':
            source = FirstHeadSource(*args, forced_head=item['variant'], **kwargs)
        else:
            source = original_class(*args, **kwargs)
        observed['source'] = source
        return source
    original_class = base.RecordedPortfolio
    with patch.object(base, 'RecordedPortfolio', factory):
        row = base.execute_episode(item['entry'], item['track'], item['seed'], models, vehicle, budget, item['max_steps'])
    source = observed['source']
    row.update(track=item['track'], variant=item['variant'], intervention=getattr(source, 'intervention', None))
    if item['track'] == 'B':
        if item['variant'] == 'baseline':
            old = existing_row(item['entry'], item['seed'], 'B')
            np.testing.assert_array_equal(row['states'], old['states'][:len(row['states'])])
            np.testing.assert_array_equal(row['commands'], old['commands'][:len(row['commands'])])
        return row
    old = existing_row(item['entry'], item['seed'], 'A')
    np.testing.assert_array_equal(row['states'], old['states'])
    np.testing.assert_array_equal(row['commands'], old['commands'])
    row['decisions'] = deepcopy(row['decisions'])
    row['selection_ms'] = list(row['selection_ms'])
    row['actual_mpc_ms'] = list(row['actual_mpc_ms'])
    row['phase_ms'] = deepcopy(row['phase_ms'])
    if not row['success']:
        raise ValueError('A尾段探针必须先精确复现到位成功')
    task = reconstruct_dataset_task(item['entry']['metadata'], root_seed=item['entry']['root_seed'], vehicle=vehicle)
    args, margin = engine_arguments(task, vehicle)
    state = VehicleState.from_array(row['states'][-1])
    controller = source.mpc
    reference = controller._progress_traj
    if reference is None or base.trajectory_digest(reference.points) != row['decisions'][-1]['global_sha256']:
        raise ValueError('不能重构或重置A尾段的实际参考对象')
    states, commands, tail_queries, hit = [state.to_array()], [], [], False
    for j in range(tail_steps):
        budget.check()
        step = row['steps'] + j
        if step % 10 == 0:
            reference, _ = source.next_trajectory(state)
            tail_queries.append(deepcopy(source.decisions[-1]))
        command = controller.compute(reference, state)
        following = args['vehicle_model'].step(state, command, .1)
        hit = not args['collision_checker'].swept_segment_free(state.to_array()[:3], following.to_array()[:3])
        commands.append([command.v, command.omega]); states.append(following.to_array())
        state = following
        if hit:
            break
    row.update(tail_states=np.asarray(states), tail_commands=np.asarray(commands).reshape(-1,2),
               tail_decisions=tail_queries, tail_collision=bool(hit), tail_completed=len(commands) == tail_steps)
    row['tail_margin_steps'] = int(not margin.pose_free(*row['tail_states'][0,:3])) + sum(
        not margin.swept_segment_free(a[:3],b[:3]) for a,b in zip(row['tail_states'][:-1],row['tail_states'][1:]))
    goal = [task.goal.x, task.goal.y, task.goal.yaw]
    row['natural_hold_diagnostics'] = {str(t): bool(row['tail_completed'] and not hit and
        stopped_samples(row['tail_states'], goal, task.tol_pos, task.tol_yaw, t).all()) for t in (.01,.05,.1)}
    row['tail_pose_within'] = bool((np.linalg.norm(row['tail_states'][:, :2] - np.asarray(goal[:2]), axis=1) < task.tol_pos).all()
                                 and (np.abs(np.arctan2(np.sin(row['tail_states'][:,2]-goal[2]), np.cos(row['tail_states'][:,2]-goal[2]))) < task.tol_yaw).all())
    return row


def identity(output):
    plan = base.read(output / 'plan.json')
    if plan['schema'] != SCHEMA or plan['torch_version'] != str(torch.__version__):
        raise ValueError('短测schema/环境变化')
    for path, sha in plan['hashes'].items():
        if base.digest(path) != sha:
            raise ValueError(f'短测冻结输入变化：{path}')
    return plan


def run(output, audit=False):
    output = Path(output)
    plan = identity(output)
    models, vehicle = base.Models(plan['source_protocol']), VehicleConfig(**plan['vehicle'])
    identities = {p:(Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in plan['hashes']}
    def verify():
        if (output / 'STOP').exists():
            raise RuntimeError('短测STOP')
        if any((Path(p).stat().st_size,Path(p).stat().st_mtime_ns) != value for p,value in identities.items()):
            raise ValueError('短测输入运行中变化')
    used = base.read(output / 'execution.json')['active_elapsed_seconds'] if (output / 'execution.json').exists() else 0.
    budget = base.old.RunBudget(output, plan['seconds'], used)
    target = output / 'audit' if audit else output
    target.mkdir(exist_ok=True)
    rows = []
    dynamics = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    def review(item):
        row, _ = storage.verify_unit(output / 'units' / record_key(item))
        task = reconstruct_dataset_task(item['entry']['metadata'], root_seed=item['entry']['root_seed'], vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        segments = [(row['states'], row['commands'])]
        if item['track'] == 'A':
            segments.append((row['tail_states'], row['tail_commands']))
        for states, commands in segments:
            if len(states) != len(commands)+1:
                raise ValueError('控制分母不符')
            for a,b,cmd in zip(states[:-1],states[1:],commands,strict=True):
                np.testing.assert_allclose(dynamics.step(VehicleState.from_array(a),ControlCmd(*cmd),.1).to_array(),b,rtol=0,atol=1e-10)
        hits = any(not args['collision_checker'].swept_segment_free(a[:3],b[:3]) for a,b in zip(row['states'][:-1],row['states'][1:]))
        margin_steps = int(not margin.pose_free(*row['states'][0,:3])) + sum(
            not margin.swept_segment_free(a[:3],b[:3]) for a,b in zip(row['states'][:-1],row['states'][1:]))
        arrived = not hits and args['terminal'].reached(VehicleState.from_array(row['states'][-1]),task.goal)
        if bool(hits) != row['collision'] or bool(arrived) != row['success'] or margin_steps != row['margin_steps']:
            raise ValueError('分支几何/到达标签不符')
        replay = execute(item, models, vehicle, budget, plan['tail_steps'])
        names = ['states', 'commands']
        if item['track'] == 'A':
            names.extend(['tail_states', 'tail_commands'])
        for name in names:
            np.testing.assert_array_equal(row[name],replay[name])
        if row['decisions'] != replay['decisions'] or row['intervention'] != replay['intervention']:
            raise ValueError('分支选择重放不同')
        if item['track']=='A':
            tail_hit = any(not args['collision_checker'].swept_segment_free(a[:3],b[:3]) for a,b in zip(row['tail_states'][:-1],row['tail_states'][1:]))
            tail_margin = int(not margin.pose_free(*row['tail_states'][0,:3])) + sum(
                not margin.swept_segment_free(a[:3],b[:3]) for a,b in zip(row['tail_states'][:-1],row['tail_states'][1:]))
            if tail_hit != row['tail_collision'] or tail_margin != row['tail_margin_steps'] or row['tail_decisions'] != replay['tail_decisions']:
                raise ValueError('A自然尾段证据不符')
        return dict(key=record_key(item),verified=True,source_completed_sha256=base.digest(output/'units'/record_key(item)/'completed.json'))
    with storage.exploration_lock(target):
        store = storage.ExplorationStore(target,verify,budget)
        for item in plan['work']:
            result,_ = store.execute(record_key(item),lambda _,it=item: review(it) if audit else execute(it,models,vehicle,budget,plan['tail_steps']))
            rows.append(result if audit else {k:v for k,v in result.items() if k not in ('states','commands','tail_states','tail_commands','phase_ms','selection_ms','actual_mpc_ms')})
            write(target/'progress.json',dict(completed=len(rows),count=plan['units']))
        report = dict(status='verified' if audit else 'completed',count=len(rows),rows=rows,
            plan_sha256=base.digest(output/'plan.json'),elapsed_seconds=budget.elapsed())
        if audit:
            report['report_sha256']=base.digest(output/'report.json')
        write(output/('independent-review.json' if audit else 'report.json'),report)
        budget.save()
    return report


def summarize(output):
    output=Path(output);plan=identity(output);r=base.read(output/'report.json');a=base.read(output/'independent-review.json')
    if a['status']!='verified' or a['count']!=plan['units'] or a['report_sha256']!=base.digest(output/'report.json'):
        raise ValueError('需要完整短测审核')
    grouped={};tails=[]
    for row in r['rows']:
        if row['track']=='A':
            tails.append(dict(parent_id=row['parent_id'],index=row['index'],pose_success=True,tail_collision=row['tail_collision'],
                tail_completed=row['tail_completed'],tail_pose_within=row['tail_pose_within'],natural_hold_diagnostics=row['natural_hold_diagnostics']))
            continue
        key=f"{row['scope']}-{row['index']}-s{row['seed']}"
        grouped.setdefault(key,dict(parent_id=row['parent_id'],scope=row['scope'],index=row['index'],seed=row['seed'],variants={}))['variants'][row['variant']]=dict(success=row['success'],collision=row['collision'],steps=row['steps'],failure=row['failure'],intervention=row['intervention'])
    for item in grouped.values():
        item['rescued_by_first_head']=[name for name in base.NAMES if item['variants'][name]['success'] and not item['variants']['baseline']['success']]
        for name in base.NAMES:
            event=item['variants'][name]['intervention']
            if not event['changed']:
                original,_=storage.verify_unit(output/'units'/f"b-{item['scope']}-{item['index']}-s{item['seed']}-baseline")
                branch,_=storage.verify_unit(output/'units'/f"b-{item['scope']}-{item['index']}-s{item['seed']}-{name}")
                np.testing.assert_array_equal(original['states'],branch['states']);np.testing.assert_array_equal(original['commands'],branch['commands'])
    result=dict(status='reviewed',preflight=plan['preflight'],diagnostic_only=True,branches=grouped,A_natural_tail=tails,
        B_current_weights_adopted=False,B_research_retained=True,A_mainline_retained=True,C_research_active=False,
        next_A_gate='establish_and_verify_sustained_stop',S9_test_consumed=False,
        caveat='Biased known-failure diagnostics; no global rate or generation impossibility claim')
    write(output/'decision.json',result)
    print(dict(status='reviewed',units=plan['units'],rescued_tasks={k:v['rescued_by_first_head']for k,v in grouped.items()},A_natural_tail=tails),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('init','run','audit','summarize'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--seconds',type=float,default=1500)
    args=parser.parse_args();torch.set_num_threads(1)
    storage.atomic_write_json=write;base.old.atomic_write_json=write
    if args.action=='init':init(args.output,args.preflight,args.seconds)
    elif args.action=='summarize':summarize(args.output)
    else:run(args.output,args.action=='audit')


if __name__=='__main__': main()
