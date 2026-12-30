import copy,dataclasses,unittest
import numpy as np
from candidate_v5 import *
from crossed_panel import inventory,source,composition_inventory,factors
from typed_credit_basis import TypedCreditBasis,NativeReadWitness

ROWS=tuple(s for s in inventory()if s.split in ('fit','cal'))
Q=np.random.default_rng(998).normal(size=64).astype(np.float32)
def model(*,enabled=True,shared=True,credit=False):
    m=CrossedCandidateV5(CandidateConfig(enabled=enabled,allow_shared_fallback=shared,enable_credit=credit))
    m.observe_window(ROWS,0)
    return m

def mock_basis(*,evidence='archived_native',separable=False):
    """Analytical fixture only. Archived label is MOCK to exercise application interface, not actual physical receipt."""
    m=TypedCreditBasis(seed=11)
    for s in ROWS:
        x=np.ones(24,dtype=np.float32)
        if separable:
            x[1:8]=np.asarray(s.bits,dtype=np.float32)*2-1
            x[8]=float(s.group%2)*2-1
        w=NativeReadWitness.from_array(s.source_id,s.revision,s.raw,0,s.split,factors(s.raw),'identity_set',x,True,evidence,'UNIT MOCK NOT PHYSICAL')
        m.observe(w)
    m.fit()
    return m

class TestCandidateV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=model()
    def test_default_and_refusal_exact_stock(self):
        for m,raw,status in [
            (CrossedCandidateV5(),ROWS[0].raw,'disabled'),
            (CrossedCandidateV5(CandidateConfig(enabled=True)),ROWS[0].raw,'unfit_stock'),
            (self.m,b'unknown','unknown_or_ambiguous_source'),
            (self.m,source(4,(0,)*7).raw,'unknown_identity'),
            (self.m,ROWS[0].raw.replace(b'R01',b'R00'),'unknown_or_ambiguous_source'),
        ]:
            for mode in ('candidate','norm_angle_sham'):
                r=m.transport(raw,Q,mode)
                self.assertEqual(r.vector_bytes,Q.tobytes());self.assertEqual(r.source_status,status)
                self.assertEqual(r.angle,0);self.assertEqual(r.used_coefficient_bytes,0)
    def test_unknown_valid_context_refusal(self):
        m=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True))
        m.observe_window([s for s in ROWS if s.bits[2]==0],0)
        r=m.transport(source(0,(0,0,1,0,0,0,0)).raw,Q)
        self.assertEqual(r.source_status,'unknown_context');self.assertEqual(r.vector_bytes,Q.tobytes())
    def test_shared_fallback_must_be_explicit(self):
        strict=model(shared=False)
        self.assertEqual(strict.summary()['chart']['active_routes'],0)
        r=strict.transport(ROWS[0].raw,Q)
        self.assertEqual(r.source_status,'unqualified_context_stock');self.assertEqual(r.vector_bytes,Q.tobytes())
        shared=self.m.transport(ROWS[0].raw,Q)
        self.assertEqual(shared.source_status,'known_context_shared_fallback');self.assertNotEqual(shared.vector_bytes,Q.tobytes())
    def test_matched_norm_angle_and_stock(self):
        for s in ROWS[::7]:
            a=self.m.transport(s.raw,Q);b=self.m.transport(s.raw,Q,'norm_angle_sham');c=self.m.transport(s.raw,Q,'stock')
            self.assertAlmostEqual(a.angle,b.angle,places=6);self.assertAlmostEqual(a.angle,.25,places=6)
            self.assertAlmostEqual(a.norm,b.norm,places=6);self.assertAlmostEqual(a.norm,c.norm,places=6)
            self.assertNotEqual(a.vector_bytes,b.vector_bytes);self.assertEqual(c.vector_bytes,Q.tobytes())
            self.assertEqual(a.anchor_sha,b.anchor_sha);self.assertEqual(a.used_coefficient_bytes,b.used_coefficient_bytes)
            with self.assertRaises(ValueError):a.vector[0]=42
        z=np.zeros(64,np.float32)
        self.assertEqual(self.m.transport(ROWS[0].raw,z).vector_bytes,z.tobytes())
    def test_both_participant_anchor_invariance(self):
        a=source(0,(0,)*7)
        b=source(0,(0,0,0,0,0,0,1))
        c=source(0,(1,0,0,0,0,0,0))
        qa,qb,qc=(self.m.transport(s.raw,Q)for s in (a,b,c))
        self.assertEqual(qa.anchor_sha,qb.anchor_sha)
        self.assertEqual(qa.anchor_sha,qc.anchor_sha[::-1])
        self.assertNotEqual(qa.bound_sha,qc.bound_sha);self.assertEqual(len(qa.participant_receipts),2)
        # Query changes neither role-attached anchor nor situation route.
        d=source(0,(0,0,0,1,0,0,0));qd=self.m.transport(d.raw,Q)
        self.assertEqual(qa.anchor_sha,qd.anchor_sha);self.assertEqual(qa.actual_chart,qd.actual_chart)
    def test_transactional_group_and_raw_refusal(self):
        m=model();before=m.snapshot()
        with self.assertRaises(ValueError):m.observe_window([dataclasses.replace(ROWS[0],source_id='forged')],1)
        self.assertTrue(m.verify_snapshot(before))
        # New raw but same literal identities assigned contrary split.
        x=composition_inventory()[0]
        with self.assertRaises(ValueError):m.observe_window([dataclasses.replace(x,split='cal' if x.group<2 else 'fit')],1)
        self.assertTrue(m.verify_snapshot(before))
        # Independent literal route groups insufficient despite new source IDs.
        with self.assertRaises(ValueError):m.observe_window([dataclasses.replace(x,split='fit')],1)
        self.assertTrue(m.verify_snapshot(before))
    def test_two_windows_and_revocation(self):
        m=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True))
        m.observe_window([s for s in ROWS if s.bits[0]==0],0)
        first=m.snapshot()
        m.observe_window([s for s in ROWS if s.bits[0]==1],1)
        self.assertFalse(m.verify_snapshot(first));self.assertEqual(m.summary()['source_count'],96)
        # Revoke all sources from one FIT group; remaining route insufficient.
        rev=[(s.source_id,s.revision)for s in ROWS if s.group==0]
        m.observe_window([],2,revoke=rev)
        r=m.transport(source(0,(0,)*7).raw,Q);self.assertEqual(r.vector_bytes,Q.tobytes());self.assertEqual(r.source_status,'revoked_or_superseded_source')
        r=m.transport(source(1,(0,)*7).raw,Q);self.assertEqual(r.source_status,'insufficient_live_route_support');self.assertEqual(r.vector_bytes,Q.tobytes())
    def test_snapshot_and_storage(self):
        snap=self.m.snapshot();self.assertTrue(self.m.verify_snapshot(snap))
        changed=copy.deepcopy(snap);changed['bindings'][0]['signs'][0]*=-1
        changed['sha256']=sha(canon({k:v for k,v in changed.items()if k!='sha256'}))
        self.assertFalse(self.m.verify_snapshot(changed))
        self.assertFalse(snap['execution_permitted'])
        s=self.m.summary()['storage'];self.assertGreater(s['chart_all_allocated_map_bytes'],s['chart_contextual_qualified_bytes'])
        self.assertEqual(s['bindings_and_sham_bytes'],3072)
        self.assertLessEqual(s['chart_contextual_qualified_bytes'],2048*8)
    def test_no_route_sham_without_qualified_chart(self):
        r=self.m.transport(ROWS[0].raw,Q,'route_sham')
        self.assertEqual(r.source_status,'no_qualified_route_sham');self.assertEqual(r.vector_bytes,Q.tobytes())
    def test_credit_reject_synthetic_and_unqualified_abstain_mock(self):
        m=model(credit=True)
        with self.assertRaises(ValueError):m.attach_credit(mock_basis(evidence='synthetic'))
        b=mock_basis();m.attach_credit(b)
        for w in b._rows[:2]:
            r=m.propose_credit(w,'orientation');self.assertEqual(r.status,'factor_unqualified_abstain')
            self.assertEqual(r.direction_bytes,w.read_bytes)
        self.assertEqual(m.summary()['storage']['credit_qualified_active_bytes'],0)
        stale=m.snapshot()
        m.observe_window([],1,revoke=[(ROWS[0].source_id,0)])
        self.assertIsNone(m.summary()['credit']);self.assertFalse(m.verify_snapshot(stale))
    def test_credit_qualified_mock_and_reconstructed_snapshot(self):
        m=model(credit=True);b=mock_basis(separable=True)
        self.assertTrue(b.summary()['factors']['orientation']['qualified'])
        m.attach_credit(b)
        w=next(w for w in b._rows if w.split=='fit')
        a=m.propose_credit(w,'orientation');n=m.propose_credit(w,'orientation','norm_sham')
        self.assertEqual(a.status,'qualified_source_factor');self.assertEqual(n.status,'qualified_source_factor')
        self.assertAlmostEqual(a.actual_norm,n.actual_norm,places=6)
        self.assertNotEqual(a.direction_bytes,n.direction_bytes)
        cal=next(w for w in b._rows if w.split=='cal')
        c=m.propose_credit(cal,'orientation');self.assertEqual(c.status,'not_enrolled_training_source_abstain')
        self.assertEqual(c.direction_bytes,cal.read_bytes)
        self.assertGreater(m.summary()['storage']['credit_qualified_active_bytes'],0)
        snap=m.snapshot();self.assertTrue(m.verify_snapshot(snap))
        b._fit['orientation'].q[0,0]+=.01
        with self.assertRaises(ValueError):m.attach_credit(b)
        self.assertTrue(m.verify_snapshot(snap))
if __name__=='__main__':unittest.main()
