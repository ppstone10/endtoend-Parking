"""逐指令重建感知规划对照的车辆状态、接触与到达结论。"""

import argparse
from collections import Counter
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


def audit(output):
    plan,report=paired.read(output/'plan.json'),paired.read(output/'report.json')
    if report['status']!='completed':raise ValueError('任务未完整完成')
    study.attribution.verify_hashes(plan['hashes'])
    protocol=plan['protocol'];data_path=Path(protocol['data'])
    data,manifest=DatasetGenerator.load(data_path),load_dataset_manifest(data_path)
    vehicle=VehicleConfig(**manifest['vehicle_model'])
    model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    baseline=study.full.by_index(paired.read(study.BASE/'report.json')['episodes'])
    expected={(i,s,m) for i in plan['indices'] for s in plan['seeds'] for m in plan['methods']}
    rows={(r['index'],r['seed'],r['method']):r for r in report['rows']}
    if set(rows)!=expected or len(rows)!=len(report['rows']) or len(list((output/'units').glob('task-*/completed.json')))!=len(expected):
        raise ValueError('任务分母错误')
    steps=0;gained=[];lost=[];paired_outcomes=[];margin_intrusions=0;dirty_units=[]
    for (i,seed,method),row in rows.items():
        restored=verify_unit(output/'units'/f'task-{i}-s{seed}-{method}')
        if restored is None or restored[0]!=row or row['meta']!=baseline[i]['meta']:raise ValueError('单元身份错误')
        task=reconstruct_dataset_task(data['task_meta'][i],root_seed=int(manifest['seed']),vehicle=vehicle)
        checker=RectangleFootprintCollisionChecker(task.task.scene.env,vehicle_length=vehicle.length,
            vehicle_width=vehicle.width,collision_margin=0.,resolution=vehicle.collision_check_resolution)
        planning_checker=RectangleFootprintCollisionChecker(task.task.scene.env,vehicle_length=vehicle.length,
            vehicle_width=vehicle.width,collision_margin=vehicle.collision_margin,resolution=vehicle.collision_check_resolution)
        terminal=TerminalChecker(task.tol_pos,task.tol_yaw)
        arrays=np.load(restored[1]/'trajectory.npz')
        state=VehicleState.from_array(data['states'][i])
        np.testing.assert_array_equal(arrays['start'],data['states'][i])
        if arrays['states'].shape!=(row['steps'],5) or arrays['cmds'].shape!=(row['steps'],2):raise ValueError('轨迹形状错误')
        collision=False;dirty=False
        for command,recorded in zip(arrays['cmds'],arrays['states'],strict=True):
            after=model.step(state,ControlCmd(float(command[0]),float(command[1])),.1)
            np.testing.assert_array_equal(after.to_array(),recorded)
            collision |= not checker.swept_segment_free(state.to_array()[:3],after.to_array()[:3])
            intrusion=not planning_checker.swept_segment_free(state.to_array()[:3],after.to_array()[:3])
            margin_intrusions+=intrusion;dirty |= intrusion
            state=after;steps+=1
        if dirty:dirty_units.append([i,seed,method])
        if collision!=row['collision'] or bool(terminal.reached(state,task.goal) and not collision)!=row['success']:
            raise ValueError(f'实际轨迹与判分不符：{i} seed{seed} {method}')
        if terminal.pos_err(state,task.goal)!=row['final_pos_err'] or terminal.yaw_err(state,task.goal)!=row['final_yaw_err']:
            raise ValueError('终态误差不符')
        if plan['mode']!='seed':
            if row['success'] and not baseline[i]['success']:gained.append(i)
            if baseline[i]['success'] and not row['success']:lost.append(i)
    outcomes=dict(Counter(r['failure'] or 'success' for r in rows.values()))
    if report['outcomes']!=outcomes or report['gained']!=gained or report['lost']!=lost:raise ValueError('汇总不符')
    if plan['mode']=='seed':
        for i in plan['indices']:
            for seed in plan['seeds']:
                before,after=rows[i,seed,'baseline'],rows[i,seed,'hold']
                paired_outcomes.append(dict(index=i,seed=seed,baseline=before['failure'] or 'success',
                    candidate=after['failure'] or 'success',gained=after['success'] and not before['success'],
                    lost=before['success'] and not after['success']))
    result=dict(status='passed',units=len(rows),control_steps=steps,outcomes=outcomes,gained=gained,lost=lost,
        paired_outcomes=paired_outcomes,planning_available=sum(r['plan'] is not None and r['plan']['status']=='planned' for r in rows.values()),
        planning_margin=vehicle.collision_margin,planning_margin_intrusions=margin_intrusions,
        units_with_planning_margin_intrusions=dirty_units,
        scope='perception_planning_auxiliary_not_network_learning',production_promoted=False)
    atomic_write_json(output/'independent-review.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    args=parser.parse_args();audit(args.output)
