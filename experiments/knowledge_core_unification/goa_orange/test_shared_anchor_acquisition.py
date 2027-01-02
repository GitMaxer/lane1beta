import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from .test_cross_space import witness
from .test_support_composition import fixture
from .shared_anchor_acquisition import select_shared_anchors
from .shared_anchor_hkb import CandidateAnchor,acquire_shared_plan_hkb,qualify_shared_plan_current,bind_shared_composition_hkb,project_shared_composition_current

def controlled(seed=25171,width=4):
    b,s,f,c,q,coords,mask=fixture(seed,width,regime='full')
    candidates=tuple(CandidateAnchor(v.anchor,v.caller_group,(i%8)//4,i%4,dict(v.packets)[0])for i,v in enumerate(f))
    return b,s,f,c,q,coords,candidates

class SharedAnchorTests(unittest.TestCase):
    def test_strata_quota_and_source_only_coverage(self):
        rng=np.random.default_rng(42);n=48;X=rng.normal(size=(n,4));ids=tuple(map(str,range(n)));groups=tuple(i//12 for i in range(n));ctx=tuple(i%12//4 for i in range(n));ordinals=tuple(i%4 for i in range(n))
        plans={m:select_shared_anchors(X,ids,groups,ctx,ordinals,quota=1,strategy=m,seed=5)for m in ('first','last','uniform','balanced','medoid','dopt','maxmin')}
        for m,p in plans.items():
            self.assertEqual(len(p.selected),12);self.assertEqual(len(p.strata),12);self.assertEqual(p.source_bytes,X.nbytes)
            self.assertEqual(p.selection_sha,select_shared_anchors(X,ids,groups,ctx,ordinals,quota=1,strategy=m,seed=5).selection_sha)
        self.assertLessEqual(plans['medoid'].coverage_rms,min(p.coverage_rms for p in plans.values())+1e-14)
        p=select_shared_anchors(X,ids,groups,ctx,ordinals,quota=1,strategy='dopt',strata_limit=8,seed=1)
        ss=set(p.strata);eligible=tuple(k for k,g,c in zip(ids,groups,ctx,strict=True)if (g,c)in ss and k not in p.selected)
        q=select_shared_anchors(X,ids,groups,ctx,ordinals,quota=1,strategy='dopt',eligible=eligible,seed=2)
        self.assertEqual(p.strata,q.strata);self.assertFalse(set(p.selected)&set(q.selected));self.assertEqual(len(p.selected)*3,24)
    def _plan(self,method='medoid'):
        b,s,f,c,q,coords,can=controlled();p=acquire_shared_plan_hkb(b,s[0],can,strategy=method,seed=19)
        self.assertEqual(p.status,'source_plan_only');self.assertEqual(p.hkb_calls,40);self.assertEqual(len(p.proof.plan.selected),10)
        chosen=tuple(v for v in f if v.anchor in p.proof.plan.selected);self.assertEqual(len(chosen),10)
        a=bind_shared_composition_hkb(b,p.proof,s,(0,1,2),chosen,c,tolerance=.03)
        self.assertEqual(a.status,'planned_prediction_model_only');self.assertEqual(a.plan_calls,40);self.assertEqual(a.composition_calls,48)
        return b,s,f,c,q,coords,can,p,chosen,a
    def test_exact_target_reads_cold_and_unselected_target_revision(self):
        b,s,f,c,q,coords,can,p,chosen,a=self._plan('dopt');state=b.dumps();v=project_shared_composition_current(b,a.proof,q[0]);self.assertEqual(v.status,'planned_numeric_prediction_only');self.assertEqual(v.plan_calls,40);self.assertEqual(v.composition_calls,49);self.assertEqual(b.dumps(),state)
        cold=project_shared_composition_current(KnowledgeBody.loads(b.dumps()),a.proof,q[0]);self.assertEqual(v.decision_sha,cold.decision_sha);self.assertEqual(v.projection.numerical_target_prediction,cold.projection.numerical_target_prediction)
        k=next(i for i,v in enumerate(f)if v.anchor not in p.proof.plan.selected)
        b.write(witness('chartB',f'chartB:{k}',f'ent{k}',coords[1][k],f'witness:{k//8}:0',labels=s[1].labels,source=f'chartB:{k}:0',revision=1),expected_prior=0)
        after=project_shared_composition_current(b,a.proof,q[0]);self.assertEqual(after.status,'planned_numeric_prediction_only');self.assertEqual(after.decision_sha,v.decision_sha)
        k=next(i for i,v in enumerate(f)if v.anchor in p.proof.plan.selected)
        b.write(witness('chartB',f'chartB:{k}',f'ent{k}',coords[1][k],f'witness:{k//8}:0',labels=s[1].labels,source=f'chartB:{k}:0',revision=1),expected_prior=0)
        self.assertEqual(project_shared_composition_current(b,a.proof,q[0]).status,'stale_support')
    def test_unselected_source_revision_refuses_before_target_reads(self):
        b,s,f,c,q,coords,can,p,chosen,a=self._plan();k=next(i for i,v in enumerate(f)if v.anchor not in p.proof.plan.selected)
        b.write(witness('chartA',f'chartA:{k}',f'ent{k}',coords[0][k],f'witness:{k//8}:0',labels=s[0].labels,source=f'chartA:{k}:0',revision=1),expected_prior=0)
        z=project_shared_composition_current(b,a.proof,q[0]);self.assertEqual(z.status,'stale_candidate_scope');self.assertEqual(z.plan_calls,40);self.assertEqual(z.composition_calls,0)
    def test_forged_target_inventory_and_plan_refuse(self):
        b,s,f,c,q,coords,can,p,chosen,a=self._plan()
        extra=next(v for v in f if v.anchor not in p.proof.plan.selected)
        z=bind_shared_composition_hkb(b,p.proof,s,(0,1,2),(*chosen,extra),c);self.assertEqual(z.status,'invalid_selected_target_inventory');self.assertEqual(z.plan_calls,0);self.assertEqual(z.composition_calls,0)
        new=(extra.anchor,*p.proof.plan.selected[1:]);bad=replace(p.proof,plan=replace(p.proof.plan,selected=new));z=qualify_shared_plan_current(b,bad);self.assertEqual(z.status,'forged_or_changed_plan')
        zz=bind_shared_composition_hkb(b,bad,s,(0,1,2),tuple(v for v in f if v.anchor in new),c);self.assertEqual(zz.status,'forged_or_changed_plan');self.assertEqual(zz.composition_calls,0)
    def test_actual_group_alias_and_foreign_namespace_refusal(self):
        b,s,f,c,q,coords,can=controlled();bad=(replace(can[0],caller_group=91),*can[1:])
        self.assertEqual(acquire_shared_plan_hkb(b,s[0],bad).status,'candidate_or_selection_refused')
        p=acquire_shared_plan_hkb(b,s[0],can);other,_,_,_,_,_,_=controlled(25181)
        self.assertEqual(qualify_shared_plan_current(other,p.proof).status,'foreign_or_invalid_plan')
