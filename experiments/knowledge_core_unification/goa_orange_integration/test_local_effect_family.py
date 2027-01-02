import json,unittest
import numpy as np
from ..hkb.contract import encode
from .test_witnessed_metric import effect_world,KW,CONTEXTS
from .witnessed_metric import WitnessedMetricSession
from .local_effect_family import LocalEffectFamily


def family_fixture(seed=701,counts=(16,8,6,0,0)):
    body,atlas,m,req,values,contexts,raw=effect_world(seed,counts)
    branches=[]
    for c in CONTEXTS:
        slots={s:tuple(x for x,k in zip(req[s],contexts[s])if k==c)for s in ('fit','cal','held')}
        branches.append(WitnessedMetricSession.fit(body,atlas,m,slots['fit'],slots['cal'],**{**KW,'contexts':(c,),'seed':seed,'reserve':0}))
    return body,atlas,m,req,values,contexts,raw,LocalEffectFamily(tuple(branches))


def change_one(body,raw,split,context,i,value):
    for k in range(2):
        x=json.loads(raw[split,context,i,k]);x['revision']=1;x['intervals']['outcome2']['low']=float(value);x['intervals']['outcome2']['high']=float(value)
        body.write(encode(x),expected_prior=0)


class LocalFamilyTests(unittest.TestCase):
    def test_exact_zero_share_and_mixture(self):
        b,a,m,r,v,c,raw,f=family_fixture();left=a.region('right').point(r['held'][0].left_anchor).coordinate;right=a.region('right').point(r['held'][0].right_anchor).coordinate
        model=f.model;da=f.branches[0].model.squared_distance(left,right,[1.],source_version=m.digest);db=f.branches[1].model.squared_distance(left,right,[1.],source_version=m.digest)
        self.assertEqual(float(model.squared_distance(left,right,[0.,1.],source_version=m.digest)),float(db))
        self.assertAlmostEqual(float(model.squared_distance(left,right,[.3,.7],source_version=m.digest)),float(.3*da+.7*db),places=15)

    def test_source_revision_refuses_only_positive_share_context(self):
        b,a,m,r,v,c,raw,f=family_fixture();held=r['held'];aa=tuple(x.left_anchor for x in held);qq=(held[0].right_anchor,held[-1].right_anchor,held[1].right_anchor)
        old=f.rank(aa,qq,shares=[[1.,0.],[0.,1.],[.5,.5]])
        change_one(b,raw,'fit','task-a',0,v['fit'][0]+.05)
        stale=f.rank(aa,qq,shares=[[1.,0.],[0.,1.],[.5,.5]])
        self.assertEqual(stale.results[0].status,'stale_context_effect_evidence');self.assertEqual(stale.results[2].status,'stale_context_effect_evidence')
        self.assertEqual(stale.results[1],old.results[1]);self.assertEqual(stale.results[0].candidates,())
        before=b.dumps();nf=f.refit_context('task-a',tuple(x for x,k in zip(r['fit'],c['fit'])if k=='task-a'),tuple(x for x,k in zip(r['cal'],c['cal'])if k=='task-a'),rank=1,seed=701)
        self.assertIs(nf.branches[1],f.branches[1]);q=nf.rank(aa,qq,shares=[[1.,0.],[0.,1.],[.5,.5]])
        self.assertEqual(q.results[1],old.results[1]);self.assertEqual(q.results[0].status,'candidate_only');self.assertEqual(q.results[2].status,'candidate_only');self.assertEqual(before,b.dumps())
        self.assertNotEqual(q.results[0].candidates[0].pins,old.results[0].candidates[0].pins)

    def test_stale_context_pure_other_never_reads_or_reports_old_pins(self):
        b,a,m,r,v,c,raw,f=family_fixture();row=r['held'][-1];a0=f.branches[0].sets[0].receipts[0];b.revoke(a0.pins[0]);q=f.rank((row.left_anchor,),(row.right_anchor,),shares=[0.,1.]);cand=q.results[0].candidates[0]
        self.assertNotIn(a0.pins[0],cand.pins);self.assertNotIn(a0.evidence_id,cand.metric_evidence)
        expected=len(a.region('left').receipts)+len(a.region('right').receipts)+sum(len(s.receipts)for s in f.branches[1].sets);self.assertEqual(q.hkb_calls,expected)

if __name__=='__main__':unittest.main()
