import unittest
from itertools import combinations
from ..hkb.body import KnowledgeBody,_receipt
from .test_current_report_relation_atlas import fixture
from .test_cross_space import witness
from .benchmark_current_report_relation_atlas import same
from .current_report_availability import direct_available_report_relations
from .current_report_batch_serving import serve_current_report_batches,_CurrentInventory
from .current_report_relation_atlas import read_report_endpoint
from dataclasses import replace

class CurrentReportBatchServingTests(unittest.TestCase):
    def _parity(self,b,r,pairs):
        ns=b._owner.namespace;direct=direct_available_report_relations(b,ns,r,pairs)
        for mode in ('auto','direct','integer','mask','vector','limb','hybrid','dense','exemplar','factorized'):
            v=serve_current_report_batches(b,ns,r,(pairs,tuple(reversed(pairs))),mode=mode,serialize_inventory=True)
            self.assertEqual(v.result.status,'reported_pair_batch_only');self.assertEqual(v.result.hkb_calls,direct.hkb_calls);self.assertEqual(v.result.raw_source_reads,direct.raw_source_reads);self.assertEqual(v.result.raw_source_bytes,direct.raw_source_bytes);self.assertGreater(v.inventory_bytes,0)
            for x,y in zip(v.result.results[:len(pairs)],direct.results,strict=True):self.assertTrue(same(x[2],y[2]))
            for x,y in zip(v.result.results[len(pairs):],reversed(direct.results),strict=True):self.assertTrue(same(x[2],y[2]))
    def test_fragmented_reverse_and_within_group_conflict(self):
        for opt in ({},{'missing':True},{'within_conflict':True}):
            b,r,v=fixture(**opt);pairs=tuple(combinations((q.context for q in r),2));pairs+=tuple((y,x)for x,y in pairs)
            prior=b.dumps();self._parity(b,r,pairs);self.assertEqual(b.dumps(),prior)
    def test_source_revision_and_unknown_refusal(self):
        b,r,v=fixture();p=(('ctx0','ctx1'),('ctx2','ctx3'));ns=b._owner.namespace;prior=serve_current_report_batches(b,ns,r,(p,))
        b.write(witness('ctx0','observer','entity',v[0,1]+.01,'actual-group-1',labels=r[0].labels,source='ctx0:1:0',event=r[0].event,revision=1),expected_prior=0)
        after=serve_current_report_batches(b,ns,r,(p,));self.assertNotEqual(prior.result.results[0][2].decision_sha,after.result.results[0][2].decision_sha);self.assertTrue(same(prior.result.results[1][2],after.result.results[1][2]))
        for sid in tuple(b._active):
            if sid.startswith('ctx0:'):b.revoke(_receipt(b._active[sid][0]))
        self._parity(b,r,p)
        b.write(witness('ctx2','observer','other',v[2,1],'different-event',labels=r[2].labels,source='event-conflict',event=r[2].event))
        self._parity(b,r,p)
    def test_exact_int64_fallback_signed_zero_and_subnormal(self):
        b,r,v=fixture(contexts=2,groups=3);ns=b._owner.namespace;rr={q.context:read_report_endpoint(b,ns,q)for q in r}
        # Pure arithmetic stress: no claim these manufactured numbers are
        # actual current HKB observations.
        for c in rr:rr[c]=replace(rr[c],values=tuple((g,((5e-324 if c=='ctx0'else 1.),0.,-0.,.5),d)for g,_,d in rr[c].values))
        d=_CurrentInventory(rr,'direct');v=_CurrentInventory(rr,'vector');self.assertEqual(v.mode,'integer_fallback')
        self.assertEqual(v.means((('ctx0','ctx1'),),2),d.means((('ctx0','ctx1'),),2))
        self.assertEqual(_CurrentInventory(rr,'limb').mode,'integer_fallback')
        for c in rr:rr[c]=replace(rr[c],values=tuple((g,((2.**-100 if c=='ctx0'else -1.),0.,-0.,.5),d)for g,_,d in rr[c].values))
        d=_CurrentInventory(rr,'direct');v=_CurrentInventory(rr,'limb');self.assertEqual(v.mode,'limb_int64');self.assertEqual(v.means((('ctx0','ctx1'),),2),d.means((('ctx0','ctx1'),),2))
    def test_foreign_inventory_and_pair_validation(self):
        b,r,v=fixture();self.assertEqual(serve_current_report_batches(b,'foreign',r,((('ctx0','ctx1'),),)).result.status,'foreign_namespace')
        self.assertEqual(serve_current_report_batches(b,b._owner.namespace,r,((('ctx0','ctx0'),),)).result.status,'incompatible_endpoint_inventory')
    def test_exact_randomized_arithmetic_and_overflow_bound(self):
        import numpy as np
        from fractions import Fraction
        rng=np.random.default_rng(411)
        b,r,v=fixture(contexts=5,groups=12);ns=b._owner.namespace;template={q.context:read_report_endpoint(b,ns,q)for q in r}
        pairs=tuple(combinations(template,2))
        modes=set()
        for spread in (0,10,40,100,800):
            for seed in range(5):
                rr={}
                for c,d in template.items():
                    vals=[]
                    for g,x,sha in d.values:
                        if rng.random()<.2:continue
                        vals.append((g,tuple(map(float,np.ldexp(rng.uniform(-1,1,4),rng.integers(-spread,1,4)))),sha))
                    rr[c]=replace(d,values=tuple(vals))
                direct=_CurrentInventory(rr,'direct');iv=_CurrentInventory(rr,'limb');modes.add(iv.mode)
                d=direct.means(pairs,2);z=iv.means(pairs,2)
                for a,b in pairs:
                    g,w=d[a,b];gg,ww=z[a,b];self.assertEqual(g,gg)
                    self.assertEqual(np.asarray(w,dtype='<f8').tobytes(),np.asarray(ww,dtype='<f8').tobytes())
                    if len(g)>=2:
                        expect=tuple(float(sum((Fraction(direct.by[b][k][j])-Fraction(direct.by[a][k][j])for k in g),Fraction(0))/len(g))for j in range(4))
                        self.assertEqual(np.asarray(expect,dtype='<f8').tobytes(),np.asarray(ww,dtype='<f8').tobytes())
        self.assertIn('limb_int64',modes);self.assertIn('integer_fallback',modes)
    def test_typed_scope_time_role_no_reads(self):
        from .test_cross_space import packet
        b,r,v=fixture();ns=b._owner.namespace
        for bad in (replace(r[1],packet=packet('ctx1','observer',time=2)),
                    replace(r[1],target_identity='other'),
                    replace(r[1],packet=packet('ctx1','entity',reverse=True),target_identity='observer')):
            z=serve_current_report_batches(b,ns,(r[0],bad),((('ctx0','ctx1'),),))
            self.assertEqual(z.result.status,'incompatible_endpoint_inventory');self.assertEqual(z.result.hkb_calls,0)
