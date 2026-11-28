import unittest
import numpy as np
from experiments.neural_ab_tracks import select_probes, stopped_samples


class TrackTests(unittest.TestCase):
    def test_stop_requires_pose_and_both_velocities(self):
        states = np.asarray([[0,0,0,0,0], [0,0,0,.2,0], [0,0,0,0,.2], [2,0,0,0,0]])
        good = stopped_samples(states, [0,0,0], .3, .2, .05)
        self.assertEqual(good.tolist(), [True, False, False, False])

    def test_selection_is_paired_and_parent_unique(self):
        rows=[]
        for scope in ('development','fresh'):
            for i in range(4):
                for seed in (0,1,2):
                    for arm in ('A','B'):
                        rows.append(dict(scope=scope,index=i,seed=seed,arm=arm,parent_id=f'{scope}-{i}',scene='S8_weigh_station',success=arm=='A',collision=arm=='B'))
        for i,scene in enumerate(('S1_parking_lot','S2_diagonal_lot')):
            for arm in ('A','B'):
                rows.append(dict(scope='development',index=20+i,seed=0,arm=arm,parent_id=f'control-{i}',scene=scene,success=True,collision=False))
        selected=select_probes(rows)
        self.assertEqual(len(selected),6)
        self.assertEqual(len({r['parent_id'] for r in selected}),6)
        self.assertEqual(selected,select_probes(list(reversed(rows))))


if __name__=='__main__': unittest.main()
