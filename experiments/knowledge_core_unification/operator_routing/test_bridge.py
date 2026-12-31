"""Actual mirrored receiver UKC/WitnessFabric. Synthetic measured windows;
no native owner/trace, no BPE, no answer-shaped observations.
"""
import copy
import concurrent.futures
import unittest
import numpy as np
from knowledge_core import KnowledgeCore,Cue,Evidence
from witness_fabric import WitnessEvent
from routing_audit import make_fit,one_path
from bridge import SourceBinding,SourceBoundRouting
from semantic_operators import Observation


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame,cls.w,cls.matrices,bank,_,_,_=make_fit(2203)
        cls.bank,cls.h=bank.checkpoint()
        cls.rng=np.random.default_rng(4411)

    def fixture(self,partner="partner"):
        core=KnowledgeCore(("agent","context","object"))
        for i,identity in enumerate(("cue","place",partner)):
            v=np.zeros(64);v[i]=1;core.add_anchor(identity,v)
        roles=(("agent","cue"),("context","place"),("object",partner))
        ws=[]
        for i in range(2):
            ws.append(core.observe(Evidence("scope",f"source{i}","occ",f"w{i}",f"source-group{i}",-1,"append",roles)))
        bindings=[]
        for role,identity in roles[:2]:
            refs=tuple((f"query-{role}-{i}",f"query-group{i}") for i in range(2))
            for e,g in refs:core.observe_cue("scope","query",role,identity,e,g)
            bindings.append(SourceBinding(Cue(role,identity,refs,"query"),"occ",tuple(ws)))
        # Guard against accidental target-role retrieval or fact lookup.
        core.query=lambda *a,**k:(_ for _ in ()).throw(AssertionError("target query"))
        core._query=core.query
        b=SourceBoundRouting(core,"scope",("agent","context"),self.bank,
                             bank_digest=self.h,frame_id=self.frame.id)
        return core,tuple(bindings),b

    def panel(self):
        _,a,h,_,x,y=one_path(self.rng,self.w,self.matrices,0)
        return a,h,x,y

    def test_actual_current_receipts_prediction_only(self):
        core,bindings,m=self.fixture();a,h,x,y=self.panel()
        before=tuple(core.anchors.digest(i) for i in ("cue","place","partner"))
        p=m.issue(x,a,h,bindings=bindings,tick=1)
        self.assertFalse(p.authority or p.execution_permitted or p.trace_authority)
        self.assertIs(m.resolve(p),p.prediction)
        closed=m.observe(p,y,tick=2)
        self.assertTrue(closed["candidate_only"])
        self.assertFalse(closed["authority"] or closed["trace_authority"])
        self.assertEqual(before,tuple(core.anchors.digest(i) for i in ("cue","place","partner")))
        with self.assertRaises(ValueError):m.resolve(p)

    def test_partner_swap_does_not_change_source_input_prediction(self):
        c,b,m=self.fixture();cc,bb,n=self.fixture("another-partner")
        a,h,x,y=self.panel()
        p=m.issue(x,a,h,bindings=b,tick=1);q=n.issue(x,a,h,bindings=bb,tick=1)
        self.assertEqual(p.source_digest,q.source_digest)
        np.testing.assert_array_equal(p.prediction,q.prediction)
        self.assertEqual(p.observation_digest,q.observation_digest)

    def test_copied_foreign_ticket_and_witness_refused(self):
        c,b,m=self.fixture();cc,bb,n=self.fixture()
        a,h,x,y=self.panel()
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=bb,tick=1)
        fake=SourceBinding(b[0].cue,b[0].occurrence,tuple(copy.copy(w) for w in b[0].witnesses))
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=(fake,b[1]),tick=1)
        p=m.issue(x,a,h,bindings=b,tick=1)
        with self.assertRaises(ValueError):m.observe(copy.copy(p),y,tick=2)
        q=n.issue(x,a,h,bindings=bb,tick=1)
        with self.assertRaises(ValueError):m.observe(q,y,tick=2)
        self.assertEqual(m._router.history,[])
        m.observe(p,y,tick=2)

    def test_revocation_at_close_no_credit(self):
        c,b,m=self.fixture();a,h,x,y=self.panel()
        p=m.issue(x,a,h,bindings=b,tick=1)
        c.observe(Evidence("scope","revoke","occ","w0","source-group0",0,"retract"))
        with self.assertRaises(ValueError):m.observe(p,y,tick=2)
        self.assertEqual(m._router.history,[])
        self.assertTrue(m._quarantined)
        with self.assertRaises(ValueError):m.resolve(p)

    def test_historical_direct_witness_revision_quarantines(self):
        c,b,m=self.fixture();a,h,x,y=self.panel()
        p=m.issue(x,a,h,bindings=b,tick=1);m.observe(p,y,tick=2)
        # Bypass core epoch intentionally: actual witness object changes.
        c.witnesses.apply(WitnessEvent("scope","r","occ","w1","source-group1",0,"retract"))
        self.assertEqual(c.epochs["scope"],m.epoch)
        a,h,x,y=self.panel()
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=b,tick=3)
        self.assertTrue(m._quarantined)
        self.assertEqual(len(m._router.history),1)

    def test_input_role_and_group_admission(self):
        c,b,m=self.fixture();a,h,x,y=self.panel()
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=tuple(reversed(b)),tick=1)
        w=b[0].witnesses[0]
        fake=SourceBinding(b[0].cue,"occ",(w,w))
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=(fake,b[1]),tick=1)
        fake=SourceBinding(Cue("agent","cue",(("unknown","a"),("also-unknown","b")),"query"),"occ",b[0].witnesses)
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=(fake,b[1]),tick=1)

    def test_invalid_endpoint_and_tick_are_atomic(self):
        c,b,m=self.fixture();a,h,x,y=self.panel()
        p=m.issue(x,a,h,bindings=b,tick=1)
        bad=Observation(y.frame,"bad",y.events,y.geometry,y.values)
        with self.assertRaises(ValueError):m.observe(p,bad,tick=2)
        with self.assertRaises(ValueError):m.observe(p,y,tick=1)
        self.assertEqual(m._router.history,[])
        m.observe(p,y,tick=2)
        a,h,x,y=self.panel()
        with self.assertRaises(ValueError):m.issue(x,a,h,bindings=b,tick=2)

    def test_foreign_thread_and_close(self):
        c,b,m=self.fixture();a,h,x,y=self.panel();p=m.issue(x,a,h,bindings=b,tick=1)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ValueError):pool.submit(m.resolve,p).result()
        self.assertIs(m.resolve(p),p.prediction)
        m.close()
        with self.assertRaises(ValueError):m.resolve(p)
        self.assertEqual(m._router.history,[])

if __name__=="__main__":
    unittest.main()
