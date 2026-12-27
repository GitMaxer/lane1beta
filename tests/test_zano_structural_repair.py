import unittest
from dataclasses import replace
import numpy as np
from tools.probes.zano_research.causal_genome import Genome,PairedResponse
from tools.probes.zano_research.structural_repair import Edit,group_proposal,plan_groups,apply_shadow,rollback_shadow
from tools.probes.zano_research.audit_structural_repair import genome,episodes,candidates,pure_batch,TRAIN,VALID

class StructuralRepairTests(unittest.TestCase):
    def setUp(self):
        self.base=genome()
        self.data=episodes(34)
        self.ev=lambda g,ids:pure_batch(g,self.data,ids)
        self.rt=self.ev(genome(True),TRAIN)
        self.rv=self.ev(genome(True),VALID)
        self.gs=candidates()
    def plan(self,**kw):
        cfg=dict(pair_budget=1224,enabled=True)
        cfg.update(kw)
        return plan_groups(self.base,self.gs,TRAIN,VALID,self.rt,self.rv,self.ev,**cfg)
    def test_group_and_exhaustive_parity(self):
        a,b=self.plan(),self.plan(screen=False)
        self.assertTrue(a.accepted)
        self.assertEqual(a.group,b.group)
        self.assertEqual(a.validation_candidate,b.validation_candidate)
        self.assertLess(a.pairs_used,b.pairs_used)
        self.assertEqual(a.group,(Edit(0,0,1),Edit(1,0,4)))
    def test_budget_abstention_no_overrun(self):
        a=self.plan(pair_budget=76)
        self.assertEqual(a.reason,"budget_exhausted")
        self.assertLessEqual(a.pairs_used,a.pair_budget)
        self.assertIsNone(a.after)
    def test_disabled_no_evaluation(self):
        def fail(*args): raise AssertionError("disabled")
        r=plan_groups(self.base,(),(),(),None,None,fail,pair_budget=0)
        self.assertEqual(r.reason,"disabled")
    def test_atomic_group_slot_exchange(self):
        g=Genome(((0,1),(0,1)),((.25,.75),(1.,0.)),((0,0),)*2,((False,False),)*2)
        q=group_proposal(g,(Edit(0,0,1),Edit(0,1,0)))
        self.assertEqual(q.targets[0],(1,0))
        self.assertEqual(q.weights,g.weights)
        self.assertEqual(q.generations[0],(1,1))
        with self.assertRaises(ValueError): group_proposal(g,(Edit(0,0,1),))
        with self.assertRaises(ValueError): group_proposal(g,(Edit(0,0,1),Edit(0,0,1)))
    def test_protected_and_stale_receipt(self):
        g=replace(self.base,protected=((True,),)+self.base.protected[1:])
        with self.assertRaises(ValueError): group_proposal(g,(Edit(0,0,1),))
        r=self.plan(); after=apply_shadow(self.base,r)
        self.assertEqual(rollback_shadow(after,r),self.base)
        with self.assertRaises(ValueError): apply_shadow(after,r)
        with self.assertRaises(ValueError): rollback_shadow(self.base,r)
        with self.assertRaises(ValueError): apply_shadow(self.base,replace(r,group=(Edit(0,0,1),)))
    def test_singleton_failure_and_joint_success(self):
        a=plan_groups(self.base,self.gs[:12],TRAIN,VALID,self.rt,self.rv,self.ev,pair_budget=400,enabled=True)
        self.assertFalse(a.accepted)
        self.assertTrue(self.plan().accepted)
    def test_masked_terminal(self):
        data=episodes(34,True); ev=lambda g,ids:pure_batch(g,data,ids)
        a=plan_groups(self.base,self.gs,TRAIN,VALID,ev(genome(True),TRAIN),ev(genome(True),VALID),
                      ev,pair_budget=1224,enabled=True)
        self.assertEqual(a.reason,"no_measurable_defect")
        self.assertEqual(a.pairs_used,len(TRAIN))
    def test_random_profiles_screen_matches_full(self):
        # Independent nonnegative response-error profiles; exact screening
        # must preserve the admission decision even with infeasible trials,
        # near ties, varying order, and validation vetoes.
        groups=self.gs[:8]
        base_graph=self.base
        for seed in range(100):
            rng=np.random.default_rng(seed)
            ids=TRAIN+VALID
            profiles={base_graph:(np.ones(48),np.zeros(48),np.ones(48))}
            for g in groups:
                graph=group_proposal(base_graph,g)
                level=rng.uniform(0,1.4)
                err=level*rng.uniform(.25,1.75,48)
                if seed%3==0: err[24:]+=1.5
                sham=np.full(48,0.02 if rng.random()<.2 else 0.)
                cost=np.full(48,1.3 if rng.random()<.2 else .9)
                profiles[graph]=(err,sham,cost)
            def ev(g,es):
                a,b,c=profiles[g]; ix=list(es)
                return PairedResponse(es,tuple((v,) for v in (np.sqrt(a[ix])+b[ix])),
                                      tuple((v,) for v in b[ix]),tuple(c[ix]))
            def reference(es):
                return PairedResponse(es,((0.,),)*len(es),((0.,),)*len(es),(0.,)*len(es))
            order=tuple(groups[i] for i in rng.permutation(len(groups)))
            args=(base_graph,order,TRAIN,VALID,reference(TRAIN),reference(VALID),ev)
            a=plan_groups(*args,pair_budget=300,enabled=True,chunk_size=3)
            b=plan_groups(*args,pair_budget=300,enabled=True,screen=False,chunk_size=3)
            self.assertEqual(a.accepted,b.accepted)
            if a.accepted:
                self.assertEqual((a.group,a.validation_candidate),(b.group,b.validation_candidate))
            self.assertLessEqual(a.pairs_used,b.pairs_used)
    def test_margin_preserves_nearby_competitor(self):
        gs=self.gs[:2]
        levels={self.base:1.,group_proposal(self.base,gs[0]):.1,
                group_proposal(self.base,gs[1]):.14}
        def ev(g,ids):
            return PairedResponse(ids,((levels[g]**.5,),)*len(ids),((0.,),)*len(ids),(1.,)*len(ids))
        def ref(ids): return PairedResponse(ids,((0.,),)*len(ids),((0.,),)*len(ids),(0.,)*len(ids))
        a=plan_groups(self.base,gs,TRAIN,VALID,ref(TRAIN),ref(VALID),ev,pair_budget=120,enabled=True)
        self.assertEqual(a.reason,"ambiguous_group")
    def test_validation_veto_without_searching_other_groups(self):
        gs=self.gs[:2]; a,b=[group_proposal(self.base,g) for g in gs]
        calls=[]
        def ev(g,ids):
            calls.append((g,ids))
            val=ids[0]>=24
            loss=1. if g==self.base else (2. if val else .1) if g==a else (.0 if val else .4)
            return PairedResponse(ids,((loss**.5,),)*len(ids),((0.,),)*len(ids),(1.,)*len(ids))
        def ref(ids): return PairedResponse(ids,((0.,),)*len(ids),((0.,),)*len(ids),(0.,)*len(ids))
        r=plan_groups(self.base,gs,TRAIN,VALID,ref(TRAIN),ref(VALID),ev,pair_budget=120,enabled=True)
        self.assertEqual(r.reason,"validation_effect_veto")
        self.assertNotIn((b,VALID),calls)
    def test_nonfinite_and_bad_provenance(self):
        def ev(g,ids): return replace(self.ev(g,ids),episode_ids=ids[::-1])
        with self.assertRaises(ValueError):
            plan_groups(self.base,self.gs,TRAIN,VALID,self.rt,self.rv,ev,pair_budget=1224,enabled=True)
        def invalid(g,ids): return replace(self.ev(g,ids),traffic=(float("nan"),)*len(ids))
        with self.assertRaises(ValueError):
            plan_groups(self.base,self.gs,TRAIN,VALID,self.rt,self.rv,invalid,pair_budget=1224,enabled=True)

if __name__=="__main__": unittest.main()
