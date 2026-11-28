import unittest

from experiments.candidate_growth_diagnostics import summarize


class GrowthDiagnosticTests(unittest.TestCase):
    def test_recovery_filter_blindspot_and_unsafe_tie_are_distinct(self):
        groups=[]
        baselines={}
        for parent,original,recovery,movement in (
            ('success',(True,False),False,1.),
            ('recoverable',(False,True),True,1.),
            ('filtered',(False,True),True,.01),
            ('blindspot',(False,False),False,1.),
        ):
            baselines[parent]=dict(success=original[0],collision=original[1],scene='S4')
            features=[[0.]*13 for _ in range(2)]
            features[0][9]=1.
            features[1][9]=movement
            groups.append(dict(parent_id=parent,partition='fit',
                frame=dict(names=['position','alternative'],selected='position',features=features,step=0),
                outcomes=[dict(head='position',success=original[0],collision=original[1]),
                    dict(head='alternative',success=recovery,collision=not recovery)]))
        report=summarize(groups,baselines)
        self.assertEqual(report['parents'],4)
        self.assertEqual(report['collision_deteriorations_labeled_tie'],1)
        self.assertEqual(report['categories'],dict(baseline_arrived=1,eligible_one_intervention_recovery_observed=1,
            recovery_only_in_movement_filtered_candidates=1,no_observed_one_intervention_recovery=1))
        self.assertFalse(report['original_branch_baseline_mismatches'])
        self.assertTrue(all('_diagnostic_eligible' not in g for g in groups))
        groups[0]['partition']='holdout'
        with self.assertRaises(ValueError):summarize(groups,baselines)


if __name__=='__main__':unittest.main()
