"""One-SE worst-regret/consensus decisions, old numeric identity unchanged."""
import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
from .sparse_observed_map import SparseFitScore,fit_sparse_family,choose_sparse_control
from .sparse_group_stability import select_stable_sparse,choose_stable_sparse,POLICIES
from .test_sparse_observed_map import data

def score(block,loss):
    a=np.asarray(loss,float)
    return SparseFitScore((block,),(2*block,2*block+1),2,.05,float(a.mean()),
                          float(a.std(ddof=1)/np.sqrt(len(a))),tuple(map(float,a)))

class SparseStabilityTests(unittest.TestCase):
    def test_one_se_worst_regret_and_consensus_choose_robust_candidate(self):
        a,b,c=score(0,(0,0,0,0,5)),score(1,(1.1,)*5),score(2,(3,)*5)
        for policy in POLICIES:
            with patch("experiments.knowledge_core_unification.goa_orange.sparse_observed_map.fit_family",side_effect=AssertionError("extra FIT")):
                d=select_stable_sparse((a,b,c),tuple(range(5)),policy=policy)
            self.assertEqual(d.original,a);self.assertEqual(d.selected,b)
            self.assertNotIn(c.blocks,d.eligible_blocks)
            self.assertLess(d.selected_worst_group_loss,d.original_worst_group_loss)
            self.assertLessEqual(d.selected.loss,d.one_se_threshold)
            self.assertEqual(d.digest,select_stable_sparse((c,b,a),tuple(range(5)),policy=policy).digest)
            self.assertFalse(d.execution_permitted)

    def test_reject_incomplete_or_forged_group_lineage(self):
        a,b=score(0,(0,0,0,0,5)),score(1,(1.1,)*5)
        with self.assertRaises(ValueError):select_stable_sparse((a,replace(b,group_losses=())),tuple(range(5)),policy="one_se_worst")
        with self.assertRaises(ValueError):select_stable_sparse((a,replace(b,loss=0.)),tuple(range(5)),policy="one_se_worst")
        with self.assertRaises(ValueError):select_stable_sparse((a,b),(1,0,2,3,4),policy="one_se_worst")

    def test_old_digest_selection_and_same_budget(self):
        X,Y,g,blocks=data();f=fit_sparse_family(X,Y,g,blocks,sizes=(1,2),ranks=(2,))
        old=choose_sparse_control(f,1,2,method="best")
        self.assertEqual(old.digest,replace(old,fit_score=replace(old.fit_score,group_losses=())).digest)
        self.assertEqual(len(old.fit_score.group_losses),len(set(g)))
        for policy in POLICIES:
            m,d=choose_stable_sparse(f,1,2,policy=policy)
            self.assertEqual(d.original,old.fit_score)
            self.assertEqual(m.map_bytes,old.map_bytes)
            self.assertEqual(m.model.effective_rank,old.model.effective_rank)

    def test_no_candidate_outside_one_se_even_lower_worst(self):
        a=score(0,(.1,.1,.1,.1,.5))
        b=score(1,(.4,)*5)
        d=select_stable_sparse((a,b),tuple(range(5)),policy="one_se_worst")
        self.assertEqual(d.selected,a)
        self.assertNotIn(b.blocks,d.eligible_blocks)
