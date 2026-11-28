"""多阶段短探索的冻结输入、可复用单元和独立审计存储。"""
from pathlib import Path
import numpy as np

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write


class Budget(base.old.RunBudget):
    def __init__(self, root, output):
        super().__init__(output, 2400)
        self.root = root

    def check(self):
        super().check()
        if (self.root / 'STOP').exists(): raise RuntimeError('探索STOP')


def setup(root, track):
    plan = base.read(root / 'plan.json')
    for name, sha in plan['hashes'].items():
        if base.digest(name) != sha: raise ValueError(f'冻结输入变化：{name}')
    output = root / track
    output.mkdir(exist_ok=True)
    budget = Budget(root, output)
    identities = {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in plan['hashes']}
    def verify():
        budget.check()
        if any((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) != v for p, v in identities.items()):
            raise ValueError('运行中输入变化')
    storage.atomic_write_json = write
    base.old.atomic_write_json = write
    return plan, output, budget, verify


def audit_units(root, output, budget, verify, items, audit_operation, *, preflight):
    audit = output / 'audit'
    audit.mkdir(exist_ok=True)
    records = []
    with storage.exploration_lock(audit):
        store = storage.ExplorationStore(audit, verify, budget)
        for item in items:
            def operation(_, item=item):
                row, _ = storage.verify_unit(output / 'units' / item['key'])
                audit_operation(item, row)
                return dict(key=item['key'], verified=True, transitions=row['steps'],
                    completed_sha256=base.digest(output / 'units' / item['key'] / 'completed.json'))
            evidence, _ = store.execute(item['key'], operation)
            assert evidence['completed_sha256'] == base.digest(output / 'units' / item['key'] / 'completed.json')
            records.append(evidence)
            write(output / 'audit-progress.json', dict(completed=len(records), count=len(items)))
    suffix = '-preflight' if preflight else ''
    write(output / f'independent-review{suffix}.json', dict(status='verified', count=len(records), units=records,
          transitions=sum(r['transitions'] for r in records), plan_sha256=base.digest(root / 'plan.json')))


def compare_execution(row, replay, fields):
    np.testing.assert_array_equal(row['states'], replay['states'])
    np.testing.assert_array_equal(row['commands'], replay['commands'])
    for field in fields:
        assert row[field] == replay[field], field
