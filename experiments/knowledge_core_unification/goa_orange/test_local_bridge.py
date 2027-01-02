import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,extract
from .test_cross_space import packet,witness
from .support_composition import ChartRows
from .support_composition_hkb import ChartAnchor,CompQuery
from .local_bridge import fit_local_bridge,replace_local_residual,_inner_ball,fit_budget_context_mean
from .local_bridge_hkb import acquire_local_bridge_hkb,project_local_bridge_current

def numeric_fixture(width=8,continuous=False):
    rng=np.random.default_rng(42);n=48
    if continuous:L=np.tile(np.linspace(-1,1,12),4);R=L+rng.uniform(-.015,.015,n)
    else:L=np.tile([-.95,-.8,-.6,-.4,-.3,-.25,.25,.3,.4,.6,.8,.95],4);R=L+rng.uniform(-.02,.02,n)
    av=rng.uniform(-1,1,width);cv=rng.uniform(-1,1,width);shift=rng.uniform(-.4,.4,width)
    A=L[:,None]*av;C=R[:,None]*cv+np.sign(R)[:,None]*shift;B1=np.zeros((n,width));B2=np.zeros((n,width));B1[:,0]=L;B2[:,0]=R
    a=tuple(f'a{i}'for i in range(n));b=tuple(f'b{i}'for i in range(n));g=tuple(i//12 for i in range(n));h=tuple(4+i//12 for i in range(n))
    return ChartRows(a,g,A),ChartRows(a,g,B1),ChartRows(b,h,B2),ChartRows(b,h,C),av

def controlled(seed=28193,width=8):
    rng=np.random.default_rng(seed);na=24;nb=24;nc=6;nh=6;n=na+nb+nc+nh
    L=np.r_[np.tile([-.06,-.045,-.025,.025,.045,.06],8)+rng.uniform(-.002,.002,na+nb),np.tile([-.045,.045],3),[-.045,.045,-.035,.035,-.115,.115]]
    av=rng.uniform(-.7,.7,width);cv=rng.uniform(-.7,.7,width);shift=rng.uniform(-.025,.025,width)
    A=L[:,None]*av;C=L[:,None]*cv+np.sign(L)[:,None]*shift;B=np.zeros((n,width));B[:,0]=L;coords=(A,B,C)
    contexts=('chartA','chartB','chartC');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)))
    labels=tuple(LABELS[:width//2]);b=KnowledgeBody(f'local-bridge-{seed}',ids,{'loc':('observer','object')});specs=[];packets={}
    groups={k:k//6 if k<na+nb else 100+(k-na-nb)//2 if k<na+nb+nc else 200+k for k in range(n)}
    mask=np.ones((n,3),bool);mask[:na,2]=False;mask[na:na+nb,0]=False
    for i,c in enumerate(contexts):
        rows=[]
        for k,key in enumerate(entities):
            if not mask[k,i]:continue
            left=f'{c}:{k}';g=groups[k]
            for z in range(2):b.write(witness(c,left,key,coords[i][k],f'witness:{g}:{z}',labels=labels,source=f'{left}:{z}'))
            raw=packet(c,left);packets[i,k]=raw;rows.append(raw)
        specs.append(RegionSpec(c,'scope',c,1,labels,tuple(rows)))
    setup=[]
    for i,s in enumerate(specs):
        pp=tuple(packets[i,k]for k in range(n)if mask[k,i]and i==int(np.flatnonzero(mask[k])[0]))
        if pp:setup.append(replace(s,packets=pp))
    read=extract(b,tuple(setup));by={p.identity:p.anchor for r in read.regions for p in r.points}
    fit=tuple(ChartAnchor(by[entities[k]],groups[k],tuple((i,packets[i,k])for i in range(3)if mask[k,i]))for k in range(na+nb))
    cal=tuple(ChartAnchor(by[entities[k]],groups[k],tuple((i,packets[i,k])for i in range(3)))for k in range(na+nb,na+nb+nc))
    q=tuple(CompQuery(by[entities[k]],packets[0,k])for k in range(na+nb+nc,n));return b,tuple(specs),fit,cal,q,coords,na,nb,nc

class LocalBridgeTests(unittest.TestCase):
    def test_strict_inner_support_and_exact_old_chart_preservation(self):
        A,B1,B2,C,av=numeric_fixture();m=fit_local_bridge(A,B1,B2,C,rank=1,clusters=2,residual_kind='rank1',budget=576)
        self.assertEqual(len(m.locals),2);self.assertLessEqual(m.model_bytes,576)
        x=np.r_[np.linspace(-.9,-.3,12),np.linspace(.3,.9,12),-2.,2.][:,None]*av
        p,g,w,base=m.predict(x);self.assertTrue(g.any());self.assertFalse(g[-2:].any());np.testing.assert_array_equal(p[-2:],base[-2:])
        new=replace_local_residual(m,0,new_bias=m.locals[0].bias+.05);q,gg,ww,bb=new.predict(x);np.testing.assert_array_equal(w,ww);np.testing.assert_array_equal(base,bb)
        self.assertTrue(np.any(w[:,0]>0));self.assertTrue(np.any(w[:,1]>0));self.assertEqual(p[w[:,0]==0].tobytes(),q[w[:,0]==0].tobytes())
        self.assertTrue(np.any(p[w[:,0]>0]!=q[w[:,0]>0]))
    def test_soft_overlap_neighborhoods_present_but_voronoi_collapse(self):
        A,B1,B2,C,av=numeric_fixture(continuous=True);x=np.linspace(-.9,.9,1000)[:,None]*av
        m=fit_local_bridge(A,B1,B2,C,rank=1,clusters=2,route='soft',budget=576)
        p,g,w,_=m.predict(x);self.assertFalse(np.any((w>0).sum(1)>1))
        m=fit_local_bridge(A,B1,B2,C,rank=1,clusters=2,route='soft',neighborhood='overlap',budget=576)
        p,g,w,_=m.predict(x);self.assertTrue(np.any((w>0).sum(1)>1));self.assertLessEqual(m.model_bytes,576)
        z=replace_local_residual(m,0,new_bias=m.locals[0].bias+.03);q,gg,ww,_=z.predict(x);np.testing.assert_array_equal(w,ww)
        self.assertEqual(p[w[:,0]==0].tobytes(),q[w[:,0]==0].tobytes())
    def test_disjoint_inner_ball_refusal_and_budget(self):
        a=np.array([[-2.],[-1.]]);b=np.array([[1.],[2.]])
        self.assertIsNone(_inner_ball(a,b))
        A,B1,B2,C,av=numeric_fixture(width=6)
        with self.assertRaises(ValueError):fit_local_bridge(A,B1,B2,C,rank=1,clusters=2,residual_kind='rank1',budget=336)
        act=np.tile(np.arange(12),4);m=fit_budget_context_mean(A,C,act,act,336);self.assertLessEqual(m.model_bytes,336)
    def test_actual_hkb_current_local_refusal_and_revisions(self):
        b,s,f,c,q,coords,na,nb,nc=controlled();prior=b.dumps();a=acquire_local_bridge_hkb(b,s,(0,1,2),f,c,tolerance=.03,budget=576)
        self.assertEqual(a.status,'local_prediction_model_only');self.assertEqual(a.hkb_calls,114)
        v=project_local_bridge_current(b,a.proof,q[0]);self.assertEqual(v.status,'local_numeric_prediction_only');self.assertEqual(v.hkb_calls,115);self.assertEqual(b.dumps(),prior)
        cold=project_local_bridge_current(KnowledgeBody.loads(b.dumps()),a.proof,q[0]);self.assertEqual(cold.decision_sha,v.decision_sha)
        outside=project_local_bridge_current(b,a.proof,q[-1]);self.assertEqual(outside.status,'local_support_refused');self.assertEqual(outside.prediction,());self.assertEqual(len(outside.global_fallback),8)
        k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
        self.assertEqual(project_local_bridge_current(b,a.proof,q[0]).decision_sha,v.decision_sha)
        b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
        self.assertEqual(project_local_bridge_current(b,a.proof,q[0]).status,'stale_support')
    def test_direct_fit_injection_and_local_forgery_refuse(self):
        b,s,f,c,q,coords,*_=controlled();extra=replace(c[0],packets=(c[0].packets[0],c[0].packets[2]));a=acquire_local_bridge_hkb(b,s,(0,1,2),(*f,extra),c);self.assertEqual(a.status,'invalid_disjoint_fit_inventory');self.assertEqual(a.hkb_calls,0)
        p=acquire_local_bridge_hkb(b,s,(0,1,2),f,c).proof
        m=replace_local_residual(p.model,0,new_bias=p.model.locals[0].bias+.05);z=project_local_bridge_current(b,replace(p,model=m),q[0]);self.assertEqual(z.status,'invalid_local_support_proof');self.assertEqual(z.hkb_calls,0)
    def test_invalid_current_policy_before_source_reads(self):
        b,s,f,c,q,coords,*_=controlled();p=acquire_local_bridge_hkb(b,s,(0,1,2),f,c).proof
        for bad in (replace(p,minimum_gain=-.1),replace(p,tolerance=float('nan')),replace(p,budget=0)):
            z=project_local_bridge_current(b,bad,q[0]);self.assertEqual(z.status,'invalid_local_policy');self.assertEqual(z.hkb_calls,0)
