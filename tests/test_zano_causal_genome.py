from dataclasses import replace
import unittest
import numpy as np
from tools.probes.zano_research.causal_genome import Genome,plan_repair
from tools.probes.zano_research.audit_causal_genome import fixture_genome,fixtures,evaluator,pure_run,TRAIN,VALID,N,STEPS

class GenomeTests(unittest.TestCase):
    def setUp(self):
        self.base=fixture_genome(1)
        self.ref=fixture_genome(2)
        self.eval=evaluator(pure_run,fixtures(33))
        self.rt=self.eval(self.ref,TRAIN)
        self.rv=self.eval(self.ref,VALID)

    def plan(self,**kwargs):
        config=dict(enabled=True)
        config.update(kwargs)
        return plan_repair(self.base,0,0,(2,3,4,5),TRAIN,VALID,
                           self.rt,self.rv,self.eval,**config)

    def test_paired_repair_identity_and_budget(self):
        r=self.plan()
        self.assertTrue(r.accepted)
        self.assertEqual(r.candidate,2)
        self.assertEqual(r.validation_candidate.effect_loss,0.)
        self.assertEqual(r.proposal.weights,self.base.weights)
        self.assertEqual(r.proposal.targets[0][0],2)
        self.assertEqual(r.retired_identity,(0,0,0))
        self.assertEqual(r.new_identity,(0,0,1))
        self.assertEqual(self.base.targets[0][0],1)

    def test_disabled_no_evaluation(self):
        def forbidden(*args): raise AssertionError("disabled called evaluator")
        r=plan_repair(self.base,0,0,(2,),TRAIN,VALID,self.rt,self.rv,forbidden)
        self.assertEqual(r.reason,"disabled")
        self.assertIsNone(r.proposal)

    def test_slot_protection_and_immutability(self):
        rows=[[1],[1],[2],[3],[4],[5]]
        protected=((True,),)+((False,),)*5
        g=Genome(rows,((1.,),)*6,((0,),)*6,protected)
        rows[0][0]=4
        self.assertEqual(g.targets[0][0],1)
        with self.assertRaises(ValueError): g.swap(0,0,2)

    def test_duplicate_active_destination_and_inactive_slot(self):
        g=Genome(((0,1),(0,1)),((.5,.5),(1.,0.)),((0,0),)*2,((False,False),)*2)
        with self.assertRaises(ValueError): g.swap(0,0,1)
        with self.assertRaises(ValueError): g.swap(1,1,1)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError): Genome(((0,),),((float("nan"),),),((0,),),((False,),))
        with self.assertRaises(ValueError): Genome(((0,),),((.5,),),((0,),),((False,),))
        with self.assertRaises(ValueError): self.base.swap(0,0,100)

    def test_hidden_common_and_masked_no_defect(self):
        ev=evaluator(pure_run,fixtures(33,masked=True))
        r=plan_repair(self.base,0,0,(2,3,4),TRAIN,VALID,ev(self.ref,TRAIN),
                       ev(self.ref,VALID),ev,enabled=True)
        self.assertEqual(r.reason,"no_measurable_defect")

    def test_validation_veto_not_reselection(self):
        ev=evaluator(pure_run,{i:(.8,np.zeros((STEPS,N))) for i in TRAIN+VALID})
        calls=[]
        def record(g,ids):
            calls.append((g.targets[0][0],ids)); return ev(g,ids)
        r=plan_repair(self.base,0,0,(2,4),TRAIN,VALID,ev(self.ref,TRAIN),
                       ev(fixture_genome(4),VALID),record,enabled=True)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason,"validation_effect_veto")
        self.assertEqual(r.candidate,2)
        self.assertNotIn((4,VALID),calls)

    def test_sham_and_traffic_veto(self):
        for mode in ("sham","traffic"):
            def bad(g,ids):
                out=self.eval(g,ids)
                if g.targets[0][0]==1: return out
                if mode=="traffic": return replace(out,traffic=tuple(2*v for v in out.traffic))
                return replace(out,on=tuple(tuple(v+.5 for v in row) for row in out.on),
                               off=tuple(tuple(v+.5 for v in row) for row in out.off))
            r=plan_repair(self.base,0,0,(2,3),TRAIN,VALID,self.rt,self.rv,bad,enabled=True)
            self.assertEqual(r.reason,"no_budget_feasible_candidate")

    def test_episode_provenance(self):
        with self.assertRaises(ValueError):
            plan_repair(self.base,0,0,(2,),TRAIN,TRAIN,self.rt,self.rt,self.eval,enabled=True)
        def wrong(g,ids): return replace(self.eval(g,ids),episode_ids=ids[::-1])
        with self.assertRaises(ValueError):
            plan_repair(self.base,0,0,(2,),TRAIN,VALID,self.rt,self.rv,wrong,enabled=True)

    def test_ambiguous_candidates(self):
        z=np.zeros((STEPS,N));z[:,2:5]=.9
        ev=evaluator(pure_run,{i:(.8,z) for i in TRAIN+VALID})
        r=plan_repair(self.base,0,0,(3,4),TRAIN,VALID,ev(self.ref,TRAIN),ev(self.ref,VALID),ev,enabled=True)
        self.assertEqual(r.reason,"ambiguous_train_repair")

if __name__=="__main__": unittest.main()
