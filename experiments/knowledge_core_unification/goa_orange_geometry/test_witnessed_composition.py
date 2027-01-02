import unittest,numpy as np
from .witnessed_composition import *
class TestWitnessedComposition(unittest.TestCase):
    def setUp(self):
        self.inv=(1,0,3,2,4,5,7,6)
        self.w=[Witness('one',((0,2,4),(4,1,5))),Witness('two',((0,2,4),)),Witness('three',((2,1,6),(0,6,4)))]
        self.b=ledger(self.w,self.inv)
    def test_inverse_source_no_fake_witness(self):
        self.assertEqual(self.b.support[3,1],frozenset((4,)))
        self.assertEqual(self.b.lineage[0,2][4],frozenset(('one','two')))
    def test_duplicate_and_bad_values(self):
        with self.assertRaises(ValueError):ledger(self.w+self.w,self.inv)
        with self.assertRaises(ValueError):ledger([Witness('x',((0,2,8),))],self.inv)
    def test_conflict_quarantine_and_restore(self):
        a=revise(self.b,add=[Witness('conflict',((3,1,5),))])
        self.assertNotIn((0,2),a.support);self.assertNotIn((3,1),a.support)
        self.assertEqual(a.conflicts[0,2],frozenset((4,5)))
        self.assertEqual(revise(a,remove=['conflict']).digest,self.b.digest)
    def test_source_revoke(self):
        a=revise(self.b,remove=['two']);self.assertEqual(a.support,self.b.support)
        self.assertNotEqual(a.digest,self.b.digest)
        b=remove_orbit(self.b,(3,1))
        self.assertNotIn((0,2),b.support);self.assertNotIn((3,1),b.support)
        self.assertNotIn((4,1),b.support)
    def test_ambiguity_and_exact_inverse_scores(self):
        t=np.random.default_rng(1).random((8,8,8));r=chart((0,2,1),self.b,t)
        self.assertEqual(r.outcomes,frozenset((4,5)))
        v=chart((0,3,1),self.b,t);self.assertEqual(v.outcomes,frozenset(self.inv[i]for i in r.outcomes))
        self.assertEqual(v.probabilities,tuple(r.probabilities[i]for i in self.inv))
    def test_unavailable_pair_dependencies(self):
        r=chart((0,0),self.b);self.assertFalse(r.outcomes)
        self.assertIn(orbit(0,0,self.inv),r.dependencies)
    def test_rank_stale_policy_refuse(self):
        r=chart((0,2,1),self.b,np.random.default_rng(1).random((8,8,8)))
        self.assertEqual(choose(r,RankPolicy(self.b.digest,0),self.b),frozenset((5,)) if r.probabilities[5]>r.probabilities[4] else frozenset((4,)))
        self.assertEqual(choose(r,RankPolicy('stale',0),self.b),r.outcomes)
    def test_tie_refuse(self):
        r=chart((0,2,1),self.b);self.assertEqual(choose(r,RankPolicy(self.b.digest,0),self.b),r.outcomes)
    def test_stale_chart_rejected(self):
        r=chart((0,2,1),self.b)
        b=revise(self.b,remove=['two'])
        with self.assertRaises(ValueError):choose(r,RankPolicy(self.b.digest,0),b)
        q=chart((0,2,1),b)
        self.assertEqual(choose(q,RankPolicy(self.b.digest,0),b),q.outcomes)
    def test_revision_no_new_singleton_from_removed_branch(self):
        old=chart((0,2,1),self.b)
        b=revise(self.b,remove=['three'])
        new=chart((0,2,1),b)
        self.assertEqual(len(new.outcomes),1)
        receipt=requalify_revision(old,new,self.b,b)
        self.assertFalse(receipt.dependency_stable)
        self.assertIsNone(receipt.retained_singleton)
    def test_revision_unaffected_retains_singleton(self):
        old=chart((0,2),self.b)
        b=revise(self.b,remove=['three'])
        new=chart((0,2),b)
        receipt=requalify_revision(old,new,self.b,b)
        self.assertTrue(receipt.dependency_stable)
        self.assertEqual(receipt.retained_singleton,4)
        with self.assertRaises(ValueError):requalify_revision(old,chart((0,),b),self.b,b)
