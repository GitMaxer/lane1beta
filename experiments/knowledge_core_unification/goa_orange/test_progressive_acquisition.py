"""Incremental current target receipts, no final CAL use in stopping."""
import unittest
import numpy as np
from .progressive_acquisition import acquire_progressive_hkb
from .anchor_acquisition import acquire_hkb
from .cross_space_ranked import project_ranked_current
from .test_anchor_acquisition import fixture
from .test_cross_space import witness

class ProgressiveAcquisitionTests(unittest.TestCase):
    def test_exact_incremental_read_and_refit_excludes_dev(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12);d,c=cv[:6],cv[6:];before=b.dumps()
        p=acquire_progressive_hkb(b,*s,f,d,c,stages=(3,10,20),ranks=(2,),min_cal_coverage=.15)
        self.assertEqual(p.stages[0].new_target_reads,3);self.assertFalse(p.stages[0].development_qualified)
        self.assertEqual(p.fit_target_reads,sum(z.new_target_reads for z in p.stages));self.assertEqual(p.dev_target_reads,6)
        self.assertTrue(p.stages[-1].development_qualified);self.assertEqual(p.cal_target_reads,6)
        self.assertEqual(p.status,'partial_overlap_candidate');self.assertEqual(b.dumps(),before)
        self.assertFalse(p.execution_permitted)
        self.assertFalse(set(v.anchor for v in d)&set(q.anchor for q in p.atlas.region('target').points))
        self.assertEqual(set(p.alignment.candidate.validation_anchors),set(v.anchor for v in c))
        same=acquire_hkb(b,*s,f,c,p.fit_target_reads,ranks=(2,),min_cal_coverage=.15)
        self.assertEqual(p.alignment.candidate.map.digest,same.alignment.candidate.map.digest)
        self.assertEqual(p.alignment.candidate.support_digest,same.alignment.candidate.support_digest)
        q=project_ranked_current(b,p.atlas,p.alignment.candidate,h);self.assertEqual(q.status,'candidate_only')

    def test_cap_dev_fail_never_reads_final_cal(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12,shift=True);d,c=cv[:6],cv[6:]
        p=acquire_progressive_hkb(b,*s,f,d,c,stages=(3,10,20),ranks=(2,),min_cal_coverage=.15)
        self.assertEqual(p.status,'cap_development_refused');self.assertEqual(p.fit_target_reads,20)
        self.assertEqual(p.cal_target_reads,0);self.assertIsNone(p.alignment)

    def test_final_cal_revision_does_not_change_stop_and_no_retry(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12);d,c=cv[:6],cv[6:]
        p=acquire_progressive_hkb(b,*s,f,d,c,stages=(3,10,20),ranks=(2,),min_cal_coverage=.15)
        # Revoke one final CAL target after original stop, without touching
        # FIT or DEV. New qualification must refuse, never buy more anchors.
        i=len(f)+len(d);b.write(witness('target',f'target:{i}',f'ent{i}',y[i],f'target:{i}:0',labels=s[1].labels,source=f'target:{i}:0',revision=1,present=False),expected_prior=0)
        q=acquire_progressive_hkb(b,*s,f,d,c,stages=(3,10,20),ranks=(2,),min_cal_coverage=.15)
        self.assertEqual([v.budget for v in p.stages],[v.budget for v in q.stages]);self.assertEqual(p.plan.selected,q.plan.selected)
        self.assertEqual(p.fit_target_reads,q.fit_target_reads);self.assertEqual(q.cal_target_reads,6)
        self.assertEqual(q.status,'final_cal_inventory_not_observed');self.assertIsNone(q.alignment)

    def test_source_partition_dependency_refuses_before_target(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12,shared=True)
        p=acquire_progressive_hkb(b,*s,f,cv[:6],cv[6:],stages=(10,20))
        self.assertEqual(p.status,'source_partition_dependency');self.assertEqual(p.fit_target_reads+p.dev_target_reads+p.cal_target_reads,0)

    def test_budget_not_exceeded_after_target_wrong_association(self):
        from dataclasses import replace
        b,s,f,cv,h,setup,x,y=fixture(ncal=12)
        p=acquire_progressive_hkb(b,*s,f,cv[:6],cv[6:],stages=(10,20))
        a,bidx=p.plan.selected[:2];ff=list(f);ff[a]=replace(f[a],target_packet=f[bidx].target_packet);ff[bidx]=replace(f[bidx],target_packet=f[a].target_packet)
        q=acquire_progressive_hkb(b,*s,tuple(ff),cv[:6],cv[6:],stages=(10,20))
        self.assertEqual(q.status,'target_inventory_not_observed');self.assertEqual(q.fit_target_reads,10);self.assertEqual(q.cal_target_reads,0)

    def test_actual_dev_final_cal_target_dependency_refused(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12,shared_dev_cal=True)
        q=acquire_progressive_hkb(b,*s,f,cv[:6],cv[6:],stages=(3,10,20),ranks=(2,),min_cal_coverage=.15)
        self.assertEqual(q.status,'development_final_cal_dependency');self.assertEqual(q.cal_target_reads,6);self.assertIsNone(q.alignment)

    def test_numeric_gate_requires_group_gain_and_observed_rank(self):
        from .benchmark_anchor_acquisition import fit_model
        from .benchmark_progressive_acquisition import dev_gate
        rng=np.random.default_rng(42);x=rng.normal(size=(20,3));g=np.repeat(np.arange(10),2);y=x@np.eye(3)
        m=fit_model(x,y,g);dx=rng.normal(size=(10,3));dy=dx.copy();dg=np.repeat(np.arange(5)+100,2)
        self.assertTrue(dev_gate(m,dx,dy,dg,4,4)['pass_gate'])
        self.assertFalse(dev_gate(m,dx,dy,dg,1,4)['pass_gate'])
        self.assertFalse(dev_gate(m,dx,-dy,dg,4,4)['pass_gate'])

    def test_explicit_total_target_cap_includes_dev_and_final_cal(self):
        b,s,f,cv,h,setup,x,y=fixture(ncal=12)
        with self.assertRaisesRegex(ValueError,'total target read cap'):
            acquire_progressive_hkb(b,*s,f,cv[:6],cv[6:],stages=(10,20),target_read_cap=31)
        q=acquire_progressive_hkb(b,*s,f,cv[:6],cv[6:],stages=(10,20),target_read_cap=32)
        self.assertLessEqual(q.fit_target_reads+q.dev_target_reads+q.cal_target_reads,32)
