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
from .disjoint_bridge_hkb import acquire_disjoint_bridge_hkb,project_disjoint_bridge_current

def controlled(seed=26171,width=4,alias=False):
    rng=np.random.default_rng(seed);na=24;nb=24;nc=6;nh=6;n=na+nb+nc+nh;L=rng.uniform(-.06,.06,(n,width));coords=[L]
    for i in (1,2):W=np.linalg.qr(rng.normal(size=(width,width)))[0]@np.diag(np.linspace(.8,1.2,width));coords.append(L@W+rng.uniform(-.004,.004,width))
    contexts=('chartA','chartB','chartC');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)))
    labels=tuple(LABELS[:width//2]);b=KnowledgeBody(f'disjoint-bridge-{seed}-{alias}',ids,{'loc':('observer','object')});specs=[];packets={}
    groups={k:k//6 if k<na+nb else 100+(k-na-nb)//2 if k<na+nb+nc else 200+k for k in range(n)}
    mask=np.ones((n,3),bool);mask[:na,2]=False;mask[na:na+nb,0]=False
    for i,c in enumerate(contexts):
        rows=[]
        for k,key in enumerate(entities):
            if not mask[k,i]:continue
            left=f'{c}:{k}';g=groups[k]
            if alias and k==na and i==1:g=0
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

class DisjointBridgeTests(unittest.TestCase):
    def test_numeric_disjoint_group_validation_and_compact_labels(self):
        rng=np.random.default_rng(42);n=24;d=6;ids=tuple(f'a{i}'for i in range(n));ids2=tuple(f'b{i}'for i in range(n));g=tuple(i//6 for i in range(n));g2=tuple(4+i//6 for i in range(n));X=rng.normal(size=(n,d));Z=rng.normal(size=(n,d));W=rng.normal(size=(d,d));V=rng.normal(size=(d,d));act=np.tile(np.arange(6),4)
        A=ChartRows(ids,g,X);B1=ChartRows(ids,g,X@W);B2=ChartRows(ids2,g2,Z);C=ChartRows(ids2,g2,Z@V)
        fam=fit_disjoint_family(A,B1,B2,C,act,act);self.assertLessEqual(fam['zero_pair_context_rank_budget'].model_bytes,fam['bridge_rank'].model_bytes)
        for m in fam.values():p,gate=m.predict(X);self.assertEqual(p.shape,X.shape);self.assertTrue(np.isfinite(p).all())
        with self.assertRaises(ValueError):fit_disjoint_family(A,B1,ChartRows(ids2,g,Z),ChartRows(ids2,g,Z@V),act,act)
    def test_actual_no_direct_fit_cold_and_unrelated_held_target(self):
        b,s,f,c,q,coords,na,nb,nc=controlled();ns=b._owner.namespace;before=b.dumps();a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),f,c,tolerance=.03)
        self.assertEqual(a.status,'disjoint_prediction_model_only');self.assertEqual(a.hkb_calls,2*(na+nb)+3*nc);self.assertEqual(len(a.proof.anchor_sets[0]),na);self.assertEqual(len(a.proof.anchor_sets[1]),nb);self.assertFalse(set(a.proof.actual_groups[0])&set(a.proof.actual_groups[1]))
        v=project_disjoint_bridge_current(b,a.proof,q[0]);self.assertEqual(v.status,'disjoint_numeric_prediction_only');self.assertEqual(v.hkb_calls,a.hkb_calls+1);self.assertEqual(b.dumps(),before)
        cold=project_disjoint_bridge_current(KnowledgeBody.loads(b.dumps()),a.proof,q[0]);self.assertEqual(v.decision_sha,cold.decision_sha);self.assertEqual(v.projection.numerical_target_prediction,cold.projection.numerical_target_prediction)
        k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
        after=project_disjoint_bridge_current(b,a.proof,q[0]);self.assertEqual(after.status,'disjoint_numeric_prediction_only');self.assertEqual(after.decision_sha,v.decision_sha)
        b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
        self.assertEqual(project_disjoint_bridge_current(b,a.proof,q[0]).status,'stale_support')
    def test_direct_or_triple_fit_rejected_before_reads(self):
        b,s,f,c,q,coords,na,nb,nc=controlled();extra=replace(c[0],packets=(c[0].packets[0],c[0].packets[2]))
        a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),(*f,extra),c);self.assertEqual(a.status,'invalid_disjoint_fit_inventory');self.assertEqual(a.hkb_calls,0)
        a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),(*f,c[0]),c);self.assertEqual(a.status,'invalid_disjoint_fit_inventory');self.assertEqual(a.hkb_calls,0)
        alias=(*f[:na],replace(f[na],caller_group=f[0].caller_group),*f[na+1:]);a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),alias,c);self.assertEqual(a.status,'invalid_disjoint_fit_inventory');self.assertEqual(a.hkb_calls,0)
    def test_actual_group_alias_and_forged_proof_refusal(self):
        b,s,f,c,q,coords,na,nb,nc=controlled(alias=True);a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),f,c,tolerance=.03);self.assertIn(a.status,('actual_fit_group_dependency_refused','inventory_or_fit_refused'))
        b,s,f,c,q,coords,na,nb,nc=controlled();a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),f,c,tolerance=.03);p=a.proof
        z=project_disjoint_bridge_current(b,replace(p,actual_groups=(p.actual_groups[0],p.actual_groups[0])),q[0]);self.assertEqual(z.status,'invalid_disjoint_fit_proof');self.assertEqual(z.hkb_calls,0)
    def test_unlabeled_arms_invariant_to_context_label_permutation(self):
        rng=np.random.default_rng(42);n=24;d=6;ids=tuple(f'a{i}'for i in range(n));ids2=tuple(f'b{i}'for i in range(n));g=tuple(i//6 for i in range(n));g2=tuple(4+i//6 for i in range(n))
        X=rng.normal(size=(n,d));Z=rng.normal(size=(n,d));W=rng.normal(size=(d,d));V=rng.normal(size=(d,d));a=np.tile(np.arange(6),4)
        A=ChartRows(ids,g,X);B1=ChartRows(ids,g,X@W);B2=ChartRows(ids2,g2,Z);C=ChartRows(ids2,g2,Z@V)
        f=fit_disjoint_family(A,B1,B2,C,a,a);r=fit_disjoint_family(A,B1,B2,C,a,np.roll(a,1))
        for name in ('bridge_rank','bridge_affine','bridge_affine_B_diag','bridge_affine_B_coral','zero_pair_diag','zero_pair_coral'):
            self.assertEqual(f[name].digest,r[name].digest)
            np.testing.assert_array_equal(f[name].predict(X)[0],r[name].predict(X)[0])
        self.assertNotEqual(f['zero_pair_context_mean'].digest,r['zero_pair_context_mean'].digest)
