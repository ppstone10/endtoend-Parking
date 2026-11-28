"""独立审核844回合：身份、实际动力学/接触、配对保旧及分场景门槛。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataset import DatasetGenerator
from experiments import portfolio_occupancy_study as study
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import verify_unit
from interfaces import ControlCmd, VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


TARGET_SCENES = ('S4_dump_area', 'S8_weigh_station')


def expected_units(baseline):
    targets = [i for i in range(300) if baseline[i]['meta']['scene_name'] in TARGET_SCENES]
    if Counter(baseline[i]['meta']['scene_name'] for i in targets) != {
            'S4_dump_area': 50, 'S8_weigh_station': 11}:
        raise ValueError('目标场景分母不是50/11')
    return ([[i, 0, arm] for i in range(300) for arm in ('baseline', 'hold')] +
            [[i, seed, arm] for seed in (1, 2) for i in targets for arm in ('baseline', 'hold')])


def paired_metrics(rows):
    """独立按每种子/每场景计算，不调用运行器的汇总函数。"""
    indexed = {(r['index'], r['seed'], r['method']): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('重复回合身份')
    gained, lost, transitions = [], [], []
    for r in rows:
        if r['method'] != 'hold':
            continue
        i, seed = r['index'], r['seed']
        before = indexed.get((i, seed, 'baseline'))
        if before is None:
            raise ValueError('缺少同种子基线')
        if before['success'] and not r['success']:
            lost.append([i, seed])
        if r['success'] and not before['success']:
            gained.append([i, seed])
        transitions.append(dict(index=i, seed=seed, before=before['failure'] or 'success',
                                after=r['failure'] or 'success'))
    groups = defaultdict(Counter)
    grouped_rows = defaultdict(list)
    for r in rows:
        key = f"seed{r['seed']}/{r['meta']['scene_name']}/{r['method']}"
        groups[key][r['failure'] or 'success'] += 1
        grouped_rows[key].append(r)
    rates = {}
    for key, group in grouped_rows.items():
        arrived = sum(r['success'] for r in group)
        collision = sum(r['collision'] for r in group)
        rates[key] = dict(count=len(group), arrived=arrived, collision=collision,
                          arrival_rate=arrived / len(group), collision_rate=collision / len(group))
    target_pass = True
    for seed in (0, 1, 2):
        for scene, expected_count in zip(TARGET_SCENES, (50, 11), strict=True):
            key = f'seed{seed}/{scene}/hold'
            value = rates.get(key)
            if value is None or value['count'] != expected_count:
                raise ValueError('目标场景/种子分母缺失')
            target_pass &= value['arrival_rate'] > .7 and value['collision_rate'] < .1
    overall = [r for r in rows if r['seed'] == 0 and r['method'] == 'hold']
    original = [r for r in rows if r['seed'] == 0 and r['method'] == 'baseline']
    if len(overall) != 300 or len(original) != 300:
        raise ValueError('seed0完整分母不是300/300')
    outcomes = Counter(r['failure'] or 'success' for r in overall)
    gate = (not lost and target_pass and sum(r['success'] for r in overall) / 300 > .7
            and sum(r['collision'] for r in overall) / 300 < .1)
    return dict(groups=dict(groups), rates=rates, gained=gained, lost=lost, transitions=transitions,
                seed0_overall=dict(count=300, outcomes=dict(outcomes)),
                seed0_baseline=dict(count=300, outcomes=dict(Counter(r['failure'] or 'success' for r in original))),
                target_basic_gate_passed=bool(target_pass), formal_gate_passed=bool(gate))


def audit_trajectory(row, arrays, start, task, vehicle, max_steps):
    """按保存的实际指令独立重建全部转移，额外规划余量单列。"""
    states, commands = arrays['states'], arrays['cmds']
    steps = row['steps']
    if states.shape != (steps, 5) or commands.shape != (steps, 2) or not 0 < steps <= max_steps:
        raise ValueError('实际轨迹分母/形状错误')
    if not np.isfinite(states).all() or not np.isfinite(commands).all():
        raise ValueError('实际轨迹存在非有限数')
    np.testing.assert_array_equal(arrays['start'], start)
    if np.any(np.abs(commands[:, 0]) > vehicle.max_v + 1e-12) or np.any(
            np.abs(commands[:, 1]) > vehicle.max_omega + 1e-12):
        raise ValueError('实际指令超出原车辆上限')
    reference = arrays['reference']
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('参考形状错误')
    if row['method'] == 'hold' and row['plan']['status'] == 'planned':
        if len(reference) != row['plan']['reference_points']:
            raise ValueError('参考与规划记录不符')
        if row['portfolio_counts'].get('perceived_plan', 0) != sum(row['portfolio_counts'].values()):
            raise ValueError('保持参考的消费次数不符')
    elif len(reference):
        raise ValueError('基线或规划不可用回合不应保存保持参考')
    model = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    contact = RectangleFootprintCollisionChecker(task.task.scene.env, vehicle_length=vehicle.length,
        vehicle_width=vehicle.width, collision_margin=0., resolution=vehicle.collision_check_resolution)
    margin = RectangleFootprintCollisionChecker(task.task.scene.env, vehicle_length=vehicle.length,
        vehicle_width=vehicle.width, collision_margin=vehicle.collision_margin,
        resolution=vehicle.collision_check_resolution)
    terminal = TerminalChecker(task.tol_pos, task.tol_yaw)
    state = VehicleState.from_array(start)
    hits, intrusions = [], []
    for k, (command, recorded) in enumerate(zip(commands, states, strict=True)):
        after = model.step(state, ControlCmd(float(command[0]), float(command[1])), .1)
        np.testing.assert_array_equal(after.to_array(), recorded)
        if not contact.swept_segment_free(state.to_array()[:3], after.to_array()[:3]):
            hits.append(k)
        if not margin.swept_segment_free(state.to_array()[:3], after.to_array()[:3]):
            intrusions.append(k)
        if k < steps - 1 and terminal.reached(after, task.goal):
            raise ValueError('到达后仍继续运行，未按原终止器停机')
        state = after
    if hits and hits != [steps - 1]:
        raise ValueError('接触后仍继续运行')
    collision = bool(hits)
    arrived = bool(terminal.reached(state, task.goal) and not collision)
    if collision != row['collision'] or arrived != row['success']:
        raise ValueError('轨迹接触/到达与汇总不符')
    if terminal.pos_err(state, task.goal) != row['final_pos_err'] or terminal.yaw_err(
            state, task.goal) != row['final_yaw_err']:
        raise ValueError('终态误差与汇总不符')
    if arrived and row['failure'] is not None or collision and row['failure'] != 'collision':
        raise ValueError('基本失败分类不符')
    return dict(steps=steps, planning_margin_intrusions=len(intrusions),
                planning_margin_clean=not intrusions, strict_arrived=arrived and not intrusions)


def audit(output):
    plan, report = paired.read(output / 'plan.json'), paired.read(output / 'report.json')
    if report['status'] != 'completed' or plan['smoke']:
        raise ValueError('仅审核完整正式作业')
    study.attribution.verify_hashes(plan['hashes'])
    frozen = paired.read(study.BASE / 'plan.json')
    baseline = study.full.by_index(paired.read(study.BASE / 'report.json')['episodes'])
    units = expected_units(baseline)
    if plan['units'] != units or plan['protocol'] != frozen['protocol'] or plan['budget_seconds'] != 21600:
        raise ValueError('正式协议或完整844身份偏离原计划')
    if (output / 'run.lock').exists() or (output / 'process-exit-code.txt').read_text(encoding='utf-8-sig').strip() != '0':
        raise ValueError('作业尚未正常退出')
    rows = report['rows']
    if [[r['index'], r['seed'], r['method']] for r in rows] != units or len(list(
            (output / 'units').glob('task-*/completed.json'))) != 844:
        raise ValueError('正式回合/完成清单分母不是844')
    data_path = Path(plan['protocol']['data'])
    data, manifest = DatasetGenerator.load(data_path), load_dataset_manifest(data_path)
    vehicle = VehicleConfig(**manifest['vehicle_model'])
    tasks = {}
    evidence = []
    for n, row in enumerate(rows, 1):
        i, seed, method = row['index'], row['seed'], row['method']
        if row['meta'] != baseline[i]['meta']:
            raise ValueError('回合元数据与冻结任务不符')
        restored = verify_unit(output / 'units' / f'task-{i}-s{seed}-{method}')
        if restored is None or restored[0] != row:
            raise ValueError('完成单元与正式报告不符')
        if seed == 0 and method == 'baseline' and any(row[k] != baseline[i][k] for k in study.full.OUTCOME_KEYS):
            raise ValueError('seed0基线未精确复现')
        if i not in tasks:
            tasks[i] = reconstruct_dataset_task(data['task_meta'][i], root_seed=int(manifest['seed']), vehicle=vehicle)
        with np.load(restored[1] / 'trajectory.npz') as arrays:
            detail = audit_trajectory(row, arrays, data['states'][i], tasks[i], vehicle, plan['protocol']['max_steps'])
        evidence.append(dict(index=i, seed=seed, method=method, scene=row['meta']['scene_name'], **detail))
        if n % 100 == 0:
            print('AUDITED', n, '/844', flush=True)
    metrics = paired_metrics(rows)
    for key in ('groups', 'gained', 'lost', 'transitions', 'seed0_overall', 'formal_gate_passed'):
        if report[key] != metrics[key]:
            raise ValueError(f'运行器汇总与独立重算不符：{key}')
    strict = defaultdict(Counter)
    for e in evidence:
        key = f"seed{e['seed']}/{e['scene']}/{e['method']}"
        strict[key].update(dict(episodes=1, control_steps=e['steps'],
            dirty_episodes=int(not e['planning_margin_clean']),
            margin_intrusions=e['planning_margin_intrusions'], strict_arrived=int(e['strict_arrived'])))
    outcomes = [e for e in evidence if e['method'] == 'hold']
    strict_pass = all(e['planning_margin_clean'] for e in outcomes)
    result = dict(status='passed', completed_units=844, paired_tasks=422,
        control_steps=sum(e['steps'] for e in evidence), frozen_files=len(plan['hashes']),
        **metrics, planning_margin=vehicle.collision_margin, planning_margin_groups=dict(strict),
        strict_margin_gate_passed=strict_pass,
        basic_and_margin_gate_passed=metrics['formal_gate_passed'] and strict_pass,
        full_acceptance_passed=False,
        nonarrival_subtype_independently_reclassified=False, control_latency_gate_evaluated=False,
        production_promoted=False, per_episode=evidence)
    atomic_write_json(output / 'independent-review.json', result)
    print({k:v for k,v in result.items() if k not in ('per_episode','transitions','rates','planning_margin_groups','groups')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit(args.output)
