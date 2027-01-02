"""Actual HKB explicit paired inventories, current direct candidate only."""
from dataclasses import replace
import unittest
import numpy as np
from .cycle_sync_hkb import PairedAnchor,CalibrationAnchor,SyncQuery,fit_sync_hkb,project_sync_current
from .cycle_sync import EDGES
from .cross_space import RegionSpec,extract
from .test_cross_space import packet,witness
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS


def fixture(seed=41,width=4,held_shift=0.):
    rng=np.random.default_rng(seed);nfit=45;ncal=6;nh=8;n=nfit+ncal+nh;L=rng.uniform(-.07,.07,(n,width));coords=[L]
    for i in (1,2):W=np.linalg.qr(rng.normal(size=(width,width)))[0]@np.diag(np.linspace(.7,1.3,width));coords.append(L@W+rng.uniform(-.01,.01,width))
    if held_shift:
        coords[1][-nh:,0]+=held_shift;coords[2][-nh:,0]-=held_shift
    contexts=('chartA','chartB','chartC');entities=tuple(f'ent{i}'for i in range(n));ids=(*entities,*(f'{c}:{i}'for c in contexts for i in range(n)));labels=tuple(LABELS[:width//2]);b=KnowledgeBody(f'sync-{seed}',ids,{'loc':('observer','object')});specs=[];packets={}
    for i,c in enumerate(contexts):
        rows=[]
        for k,key in enumerate(entities):
            if k<nfit and i not in EDGES[k//15]:continue # third observation truly absent
            left=f'{c}:{k}';group=(k%15)//3 if k<nfit else k
            for j in range(2):b.write(witness(c,left,key,coords[i][k],f'witness:{group}:{j}',labels=labels,source=f'{left}:{j}'))
            raw=packet(c,left);packets[i,k]=raw;rows.append(raw)
        specs.append(RegionSpec(c,'scope',c,1,labels,tuple(rows)))
    # Caller inventory setup observes actual source endpoints; held query
    # anchor identity derived ONLY from chartA, not chartB/C target audits.
    setup_specs=[]
    for i,s in enumerate(specs):
        pp=[]
        for k in range(n):
            if k<nfit and i==EDGES[k//15][0] or k>=nfit and i==0:pp.append(packets[i,k])
        setup_specs.append(replace(s,packets=tuple(pp))) if pp else None
    setup=extract(b,tuple(setup_specs));by={p.identity:p.anchor for r in setup.regions for p in r.points}
    pair=tuple(PairedAnchor(EDGES[k//15],by[entities[k]],packets[EDGES[k//15][0],k],packets[EDGES[k//15][1],k],(k%15)//3)for k in range(nfit))
    cal=tuple(CalibrationAnchor(by[entities[k]],tuple(packets[i,k]for i in range(3)),k)for k in range(nfit,nfit+ncal))
    q=tuple(SyncQuery(by[entities[k]],packets[0,k])for k in range(nfit+ncal,n))
    return b,tuple(specs),pair,cal,q,setup,coords

class CycleSyncHKBTests(unittest.TestCase):
    def test_exact_typed_mismatched_inventory_and_query_target_not_read(self):
        b,s,p,c,q,setup,coords=fixture();before=b.dumps();a=fit_sync_hkb(b,s,p,c,tolerance=.025)
        self.assertEqual(a.hkb_calls,2*len(p)+3*len(c));self.assertEqual(a.fit_rows,(30,30,30));self.assertEqual(a.fit_groups,5);self.assertEqual(a.cal_groups,6)
        proof=next(x for x in a.proofs if x.model.kind=='ridge_sync');self.assertEqual(len(proof.routes),6)
        self.assertTrue(all(set(v.anchor for v in q).isdisjoint(x.anchor for x in r.points)for r in proof.support))
        out=project_sync_current(b,proof,0,2,q[0]);self.assertEqual(out.status,'numeric_candidate_only');self.assertEqual(out.hkb_calls,a.hkb_calls+1);self.assertFalse(out.execution_permitted)
        np.testing.assert_allclose(out.numerical_target_candidate,coords[2][-len(q)],rtol=0,atol=.001);self.assertEqual(b.dumps(),before)
        self.assertFalse(any(role[1]=='chartC' and role[5].endswith(f':{len(p)+len(c)}')for role in out.roles))
        # Revise a selected FIT chart observation, then old proof stale.
        first=p[0];b.write(witness('chartA','chartA:0','ent0',coords[0][0], 'witness:0:0',labels=s[0].labels,source='chartA:0:0',revision=1,present=False),expected_prior=0)
        self.assertEqual(project_sync_current(b,proof,0,2,q[0]).status,'stale_support')

    def test_forged_target_scope_refused_before_any_source_read(self):
        b,s,p,c,q,setup,coords=fixture();a=fit_sync_hkb(b,s,p,c,tolerance=.025);proof=next(x for x in a.proofs if x.model.kind=='spectral')
        # Use target chart C held query packet to enlarge proof scope.
        extra=extract(b,(replace(proof.support[2].spec,packets=(*proof.support[2].spec.packets, s[2].packets[-1])),)).region('chartC')
        bad=project_sync_current(b,replace(proof,support=(*proof.support[:2],extra)),0,2,q[0]);self.assertEqual(bad.status,'invalid_exact_support_scope');self.assertEqual(bad.hkb_calls,0)
