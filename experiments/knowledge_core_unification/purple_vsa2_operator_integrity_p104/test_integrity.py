import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import record,PATHS,target
from ..hkb.contract import LABELS
from ..hkb.readplan import ReadPlan
from ..hkb.trajectory import travel
from ..hkb.superposition import values
from .repro import setup,alter_plan,alter_program

class OperatorIntegrity(unittest.TestCase):
    def test_coherent_cache_rotation_and_theta_mutation(self):
        for seed in (9767,9773,9781):
            for width in (256,512):
                w,m,p,maps,q,key,plan=setup(seed,width)
                self.assertTrue(p.current() and p.content_current())
                self.assertTrue(plan.content_current())
                a=alter_plan(plan,width)
                self.assertFalse(a.content_current())
                self.assertEqual(a.recover(m,key)[0],"invalid_plan")
                self.assertEqual(travel(m,p,q,PATHS[0],plan=a).status,"invalid_plan")
                bad=alter_program(p)
                self.assertFalse(bad.current())
                self.assertFalse(bad.content_current())
                self.assertEqual(travel(m,bad,q,PATHS[0]).status,"invalid_theta")
                self.assertEqual(travel(m,p,q,PATHS[0],plan=plan).status,"inferred")

    def test_same_layout_new_M_retains_exact_plan_and_theta(self):
        w,m,p,maps,q,key,plan=setup(9767,256)
        old=travel(m,p,q,PATHS[0],plan=plan)
        new_state={k:tuple(np.roll(v,1)) for k,v in w.states["held-0"].items()}
        record(w.body,"obs-held-0","held-0",new_state,1)
        self.assertEqual(plan.recover(m,key)[0],"stale")
        updated=m.refresh()
        self.assertEqual(plan,ReadPlan.compile(updated,key))
        self.assertEqual(p.digest,old.theta)
        fresh=travel(updated,p,q,PATHS[0],plan=plan)
        self.assertEqual(fresh.status,"inferred")
        self.assertNotEqual(old.inferred,fresh.inferred)
        self.assertEqual(old.theta,fresh.theta)
        expected=target(new_state,PATHS[0],maps)
        for k,v in fresh.inferred:
            np.testing.assert_allclose(v,expected[LABELS.index(k)],atol=1e-10)
        np.testing.assert_allclose(values(plan.recover(updated,key)[1]),
                                   values(updated.recover(key)[1]),atol=1e-10)
        self.assertEqual(replace(plan,digest="").recover(updated,key)[0],"invalid_plan")

    def test_joint_interfaces_refuse_tampered_program(self):
        from ..purple_vsa2_joint_trajectory_p101.test_joint_trajectory import setup as joint_setup, alt, P, Q
        from ..purple_vsa2_joint_trajectory_p101.joint_trajectory import read
        from ..global_merge.unified_read import read as unified
        w,a,v,m,p,_=joint_setup(9621,256)
        q=w.queries["held-0"]
        wrong=alter_program(p)
        self.assertEqual(unified(m,wrong,q,a,v,PATHS[0]).status,"invalid_theta")
        frame=read(m,wrong,alt(q,[(P,P),(Q,Q)]),a,v,PATHS[0])
        self.assertEqual(frame.status,"invalid_theta")
        self.assertFalse(frame.branches)
        self.assertFalse(frame.marginals)
        self.assertFalse(frame.execution_permitted)


if __name__=="__main__":unittest.main()
