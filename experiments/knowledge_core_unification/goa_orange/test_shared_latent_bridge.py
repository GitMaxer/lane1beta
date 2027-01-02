import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,extract
from .test_cross_space import packet,witness
from .support_composition import ChartRows
from .support_composition_hkb import ChartAnchor,CompQuery
from .disjoint_bridge import fit_disjoint_family
from .shared_latent_bridge import fit_shared_latent,collapsed_simple_control
from .shared_latent_hkb import acquire_shared_latent_hkb,project_shared_latent_current

def controlled(seed=27201,width=4,nonoverlap=False):
    rng=np.random.default_rng(seed);na=24;nb=24;nc=6;nh=6;n=na+nb+nc+nh;L=rng.uniform(-.05,.05,(n,2))
    A=L@rng.uniform(-1,1,(2,width));C=L@rng.uniform(-1,1,(2,width));B=np.zeros((n,width));B[:,:2]=L
    if nonoverlap:B[na:na+nb,:2]=0.;B[na:na+nb,2:4]=L[na:na+nb]
    coords=(A,B,C);contexts=('chartA','chartB','chartC');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)))
    labels=tuple(LABELS[:width//2]);b=KnowledgeBody(f'shared-latent-{seed}-{nonoverlap}',ids,{'loc':('observer','object')});specs=[];packets={}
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

def numeric_fixture(nonoverlap=False,lowvariance=False,width=4):
    rng=np.random.default_rng(42);n=24;L=rng.normal(size=(n,2));R=rng.normal(size=(n,2));X=L@rng.normal(size=(2,width));C=R@rng.normal(size=(2,width));B1=np.zeros((n,width));B2=np.zeros((n,width));B1[:,:2]=L;B2[:,:2]=R
    if nonoverlap:B2[:,:2]=0.;B2[:,2:4]=R
    if lowvariance:B2[:,1]*=.001
    a=tuple(f'a{i}'for i in range(n));b=tuple(f'b{i}'for i in range(n));g=tuple(i//6 for i in range(n));h=tuple(4+i//6 for i in range(n))
    return ChartRows(a,g,X),ChartRows(a,g,B1),ChartRows(b,h,B2),ChartRows(b,h,C)

class SharedLatentTests(unittest.TestCase):
    def test_exact_common_measured_span_and_budget(self):
        A,B1,B2,C=numeric_fixture()
        for kind in ('pooled_pca','whitened_sum','harmonic','overlap_harmonic'):
            m=fit_shared_latent(A,B1,B2,C,kind,2,budget=320);self.assertEqual(m.measured_support_rank,2);self.assertGreater(m.overlap_min,.05);self.assertLessEqual(m.model_bytes,320)
            self.assertEqual(m.basis.shape,(4,2));self.assertEqual(m.predict(A.values)[0].shape,A.values.shape)
            with self.assertRaises(ValueError):fit_shared_latent(A,B1,B2,C,kind,3)
        m=fit_shared_latent(A,B1,B2,C,'harmonic',2);self.assertLess(m.model_bytes,320)
    def test_disjoint_span_and_low_overlap_refuse(self):
        for kind in ('pooled_pca','whitened_sum','harmonic','overlap_harmonic'):
            with self.assertRaises(ValueError):fit_shared_latent(*numeric_fixture(nonoverlap=True),kind,1)
            with self.assertRaises(ValueError):fit_shared_latent(*numeric_fixture(lowvariance=True),kind,2)
    def test_source_only_orientation_and_collapsed_baseline(self):
        A,B1,B2,C=numeric_fixture(width=8);act=np.tile(np.arange(6),4);m=fit_shared_latent(A,B1,B2,C,'harmonic',2,mode='context_gated',budget=640,act1=act,act2=act)
        self.assertLessEqual(m.model_bytes,640);self.assertEqual(m.predict(A.values)[0].shape,A.values.shape)
        base=fit_disjoint_family(A,B1,B2,C,act,act)['bridge_rank'];c=collapsed_simple_control(base)
        np.testing.assert_allclose(c.predict(A.values)[0],base.predict(A.values)[0],rtol=0,atol=1e-12);self.assertLess(c.model_bytes,m.model_bytes)
    def test_actual_hkb_current_cold_revision_and_no_target_read(self):
        b,s,f,c,q,coords,na,nb,nc=controlled();prior=b.dumps();a=acquire_shared_latent_hkb(b,s,(0,1,2),f,c,rank=2,tolerance=.03)
        self.assertEqual(a.status,'shared_latent_prediction_model_only');self.assertEqual(a.proof.model.measured_support_rank,2);self.assertEqual(a.hkb_calls,114)
        v=project_shared_latent_current(b,a.proof,q[0]);self.assertEqual(v.status,'latent_numeric_prediction_only');self.assertEqual(v.hkb_calls,115);self.assertEqual(v.latent_rank,2);self.assertEqual(v.unknown_B_complement,2);self.assertEqual(len(v.latent_candidate),2);self.assertEqual(b.dumps(),prior)
        cold=project_shared_latent_current(KnowledgeBody.loads(b.dumps()),a.proof,q[0]);self.assertEqual(v.decision_sha,cold.decision_sha);self.assertEqual(v.prediction,cold.prediction)
        k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
        self.assertEqual(project_shared_latent_current(b,a.proof,q[0]).decision_sha,v.decision_sha)
        b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
        self.assertEqual(project_shared_latent_current(b,a.proof,q[0]).status,'stale_support')
    def test_actual_nonoverlap_and_direct_fit_injection_refuse(self):
        b,s,f,c,q,coords,*_=controlled(nonoverlap=True);a=acquire_shared_latent_hkb(b,s,(0,1,2),f,c,rank=1,tolerance=.03);self.assertEqual(a.status,'latent_overlap_or_fit_refused')
        b,s,f,c,q,coords,*_=controlled();extra=replace(c[0],packets=(c[0].packets[0],c[0].packets[2]));a=acquire_shared_latent_hkb(b,s,(0,1,2),(*f,extra),c);self.assertEqual(a.status,'invalid_disjoint_fit_inventory');self.assertEqual(a.hkb_calls,0)
        p=acquire_shared_latent_hkb(b,s,(0,1,2),f,c).proof
        bad=replace(p,model=replace(p.model,basis=p.model.basis.reshape(-1)));z=project_shared_latent_current(b,bad,q[0]);self.assertEqual(z.status,'invalid_disjoint_latent_proof');self.assertEqual(z.hkb_calls,0)
    def test_invalid_budget_threshold_and_rank_refuse(self):
        for kwargs in ({'budget':1},{'max_condition':float('nan')},{'min_overlap':0.},{'mode':'context_gated'}):
            with self.assertRaises(ValueError):fit_shared_latent(*numeric_fixture(),'harmonic',2,**kwargs)
