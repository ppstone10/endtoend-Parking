"""已审计A驾驶前缀的零速完成续接；不是新的道路闭环或真实制动测试。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments import shared_planner_benefit as base
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.exploration_store import exploration_lock, verify_unit
from experiments.shared_planner_bank import engine_arguments
from experiments.shared_planner_benefit_io import bounded_atomic_writer
from interfaces import VehicleState
from runtime.parking_completion import ParkingCompletion
from sim import VehicleConfig
from training.reporting import atomic_write_json


SOURCE=Path('runs/verification/shared-planner-benefit-20261123')
write=bounded_atomic_writer(atomic_write_json)


def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    p,r,a=(base.read(SOURCE/n) for n in ('plan.json','report.json','independent-review.json'))
    if a['status']!='verified' or a['report_sha256']!=base.digest(SOURCE/'report.json'):
        raise ValueError('需要已审核A驾驶数据')
    tasks={(t['scope'],t['index']):t for t in p['tasks']}
    modelspec=VehicleConfig(**p['vehicle'])
    inputs=[Path(__file__),Path('runtime/parking_completion.py'),Path('spec/parking_completion.md'),SOURCE/'report.json',SOURCE/'independent-review.json']
    hashes={str(f.resolve()):base.digest(f)for f in inputs}
    plan=dict(schema='a-parking-completion-v1',source=str(SOURCE.resolve()),hashes=hashes,
        parameters=dict(max_abs_v=.01,max_abs_omega=.01,hold_seconds=2.,dt=.1),
        source_pose_episodes=930,expected_successful_prefixes=858,vehicle=p['vehicle'],
        research_only=True,default_engine_changed=False,dynamics_assumption='instantaneous_velocity_command_static_world',
        no_deceleration_or_real_vehicle_claim=True,S9_test_read=False)
    write(output/'plan.json',plan)
    outcomes=[]
    with exploration_lock(output):
        for row in r['episodes']:
            if row['arm']!='A' or not row['success']:continue
            entry=tasks[(row['scope'],row['index'])]
            source_row,_=verify_unit(SOURCE/'units'/base.key_for(entry,row['seed'],'A'))
            task=reconstruct_dataset_task(entry['metadata'],root_seed=entry['root_seed'],vehicle=modelspec)
            args,margin=engine_arguments(task,modelspec)
            state=VehicleState.from_array(source_row['states'][-1])
            stop=ParkingCompletion(task.tol_pos,task.tol_yaw)
            states=[state.to_array()];commands=[]
            for _ in range(20):
                cmd=stop.command(state,task.goal)
                if cmd is None:raise ValueError('未到位不得启用停车完成')
                next_state=args['vehicle_model'].step(state,cmd,.1)
                np.testing.assert_array_equal(next_state.to_array()[:3],state.to_array()[:3])
                if cmd.v!=0 or cmd.omega!=0 or next_state.v!=0 or next_state.omega!=0:
                    raise ValueError('理论零速执行状态不符')
                stop.observe(next_state,task.goal,.1)
                commands.append([cmd.v,cmd.omega]);states.append(next_state.to_array());state=next_state
            # 每步位姿已逐值确认不变，静态环境的连续扫掠等于同一个完整车体位姿检查。
            physical_free=args['collision_checker'].pose_free(state.x,state.y,state.yaw)
            margin_free=margin.pose_free(state.x,state.y,state.yaw)
            if not stop.complete or not physical_free:raise ValueError('停车续接未完成或发生实体接触')
            result=dict(scope=row['scope'],index=row['index'],seed=row['seed'],parent_id=row['parent_id'],
                complete=True,held_seconds=stop.held_seconds,source_unit_sha256=base.digest(SOURCE/'units'/base.key_for(entry,row['seed'],'A')/'completed.json'),
                states=np.asarray(states).tolist(),commands=commands,physical_free=True,margin_free=bool(margin_free))
            outcomes.append(result)
        if len(outcomes)!=858:raise ValueError('A停车续接分母错误')
        for f,sha in hashes.items():
            if base.digest(f)!=sha:raise ValueError('停车验证输入变化')
        report=dict(status='verified_model_continuation',count=len(outcomes),transitions=20*len(outcomes),
            outcomes=outcomes,road_metrics_unchanged=True,position_identity_verified_each_step=True,
            continuity_claim='cached audited driving prefix plus explicit completion phase',
            braking_distance_validated=False,physical_vehicle_validated=False,
            by_scope={scope:dict(source_count=300 if scope=='development' else 630,source_pose_success=283 if scope=='development' else 575,
                completed=sum(o['scope']==scope for o in outcomes))for scope in ('development','fresh')})
        write(output/'report.json',report)
    print(dict(status=report['status'],completed=len(outcomes),transitions=report['transitions']),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
