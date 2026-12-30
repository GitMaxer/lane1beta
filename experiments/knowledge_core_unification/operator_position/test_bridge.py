import copy
import concurrent.futures
import unittest
from dataclasses import replace
import numpy as np
from knowledge_core import KnowledgeCore, Cue, Evidence
from witness_fabric import WitnessEvent
from bridge import PositionSourceScope, PathProof, StepProof, source_id, step_id, ROLES
from position_audit import structured

class SourceTests(unittest.TestCase):
    def fixture(self):
        c=KnowledgeCore(ROLES)
        counter=0
        def anchor(name):
            nonlocal counter
            if name not in c.anchors._idx:
                v=np.zeros(64); v[counter%64]=1; counter+=1; c.add_anchor(name,v)
        def path(actor,actions,doc):
            raw=(actor+" "+" ".join(actions)).encode(); actor_span=(0,len(actor.encode()))
            marker=source_id(doc,"r1",raw)
            for a in (actor,marker,*actions,*(f"pos:{p}" for p in range(len(actions)))): anchor(a)
            refs=tuple((f"{doc}:cue:{i}",f"cg{i}") for i in range(2))
            for e,g in refs:c.observe_cue("scope",doc,"actor",actor,e,g)
            cue=Cue("actor",actor,refs,doc); steps=[]; end=actor_span[1]
            for p,a in enumerate(actions):
                beg=end+1; end=beg+len(a.encode()); span=(beg,end)
                occ=step_id(marker,actor_span,span,p)
                roles=tuple(zip(ROLES,(actor,a,f"pos:{p}",marker)))
                ws=tuple(c.observe(Evidence("scope",f"{doc}:{p}:{j}",occ,f"w{j}",f"g{j}",-1,"append",roles)) for j in range(2))
                steps.append(StepProof(a,span,ws))
            return PathProof(doc,"r1",raw,cue,actor_span,tuple(steps))
        law=structured(110,d=8); rng=np.random.default_rng(112)
        batches=[]
        # Two action types in fit positions 0/1; independent actor identities
        # at select pos2 and calibration pos3, full-rank observations per batch.
        for p in range(4):
            for a in range(2):
                stage=0 if p<2 else p-1
                proofs=tuple(path(f"actor-{stage}-{p}-{a}-{i}",(str(a),)*(p+1),f"d{p}-{a}-{i}") for i in range(8))
                x,_=np.linalg.qr(rng.normal(size=(8,8)))
                batches.append((stage,p,a,proofs,x,x@law[a,p]))
        test=path("тест",("0","1","0","1","0"),"test")
        c.query=lambda *a,**k:(_ for _ in ()).throw(AssertionError("fact/target lookup forbidden"))
        scope=PositionSourceScope(c,"scope")
        return c,scope,batches,test,law

    def enroll(self,c,s,batches):
        splits=[[],[],[]]
        for i,(stage,p,a,proofs,x,y) in enumerate(batches):
            batch=s.capture(proofs,x,y,position=p,world=f"world{i}",group=f"group{i}",start_tick=2*i,terminal_tick=2*i+1)
            splits[stage].append(batch)
        return splits

    def test_end_to_end_source_qualified_fit_and_order(self):
        c,s,b,t,law=self.fixture(); splits=self.enroll(c,s,b); result=s.fit(*splits)
        self.assertTrue(result["accepted"]); self.assertEqual(result["kind"],"power")
        self.assertEqual(result["max_position"],4)
        x=np.eye(8)[:1]; y=x
        for p,a in enumerate((0,1,0,1,0)): y=y@law[a,p]
        receipt=s.issue(t,x,tick=20)
        self.assertTrue(receipt.accepted); self.assertFalse(receipt.authority or receipt.execution_permitted or receipt.trace_authority)
        np.testing.assert_allclose(s.resolve(receipt),y,atol=1e-10)
        closed=s.observe(receipt,y,tick=21)
        self.assertFalse(closed["next_window_veto"] or closed["authority"])
        with self.assertRaises(ValueError):s.resolve(receipt)

    def test_exact_capture_and_byte_span(self):
        c,s,b,t,law=self.fixture(); _,p,a,proofs,x,y=b[0]
        forged=replace(proofs[0],raw=proofs[0].raw+b"!")
        with self.assertRaises((ValueError,KeyError)):
            s.capture((forged,*proofs[1:]),x,y,position=p,world="w",group="g",start_tick=0,terminal_tick=1)
        splits=self.enroll(c,s,b)
        with self.assertRaises(ValueError):s.fit([copy.copy(splits[0][0]),*splits[0][1:]],*splits[1:])
        self.assertTrue(s.fit(*splits)["accepted"])
        for bad in (replace(t,steps=tuple(reversed(t.steps))),
                    replace(t,actor_span=(0,2)),
                    replace(t,steps=(replace(t.steps[0],witnesses=tuple(copy.copy(w) for w in t.steps[0].witnesses)),*t.steps[1:]))):
            with self.assertRaises((ValueError,KeyError)):s.issue(bad,np.eye(8)[:1],tick=20)

    def test_prior_only_veto_and_terminal_atomicity(self):
        c,s,b,t,law=self.fixture(); s.fit(*self.enroll(c,s,b))
        x=np.eye(8)[:1]; a=s.issue(t,x,tick=20)
        with self.assertRaises(ValueError):s.observe(copy.copy(a),x,tick=21)
        with self.assertRaises(ValueError):s.observe(a,np.ones((2,8)),tick=21)
        self.assertTrue(a.accepted)
        result=s.observe(a,x,tick=21)
        self.assertTrue(result["next_window_veto"])
        z=s.issue(t,x,tick=22)
        self.assertFalse(z.accepted); np.testing.assert_array_equal(z.prediction,x)

    def test_revocation_historical_direct_and_pending(self):
        for direct in (True,False):
            c,s,b,t,law=self.fixture(); s.fit(*self.enroll(c,s,b)); a=s.issue(t,np.eye(8)[:1],tick=20)
            w=(b[0][3][0] if direct else t).steps[0].witnesses[0]
            if direct:
                c.witnesses.apply(WitnessEvent("scope","revoke",w.subject,w.witness,w.group,w.rev,"retract"))
            else:
                c.observe(Evidence("scope","revoke",w.subject,w.witness,w.group,w.rev,"retract"))
            with self.assertRaises(ValueError):s.resolve(a)
            self.assertTrue(s._quarantined);self.assertIsNone(s._bank)

    def test_foreign_owner_and_conflict(self):
        c,s,b,t,law=self.fixture(); s.fit(*self.enroll(c,s,b))
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ValueError):pool.submit(s.issue,t,np.eye(8)[:1],tick=20).result()
        w=t.steps[0].witnesses[0]
        bad=tuple((k,0 if k=="__polarity__" else v) for k,v in w.claims)
        c.witnesses.apply(WitnessEvent("scope","contradiction",w.subject,"other","g3",-1,"append",bad))
        with self.assertRaises(ValueError):s.issue(t,np.eye(8)[:1],tick=20)
        s.close()
        with self.assertRaises(ValueError):s.issue(t,np.eye(8)[:1],tick=20)

    def test_exact_cue_document_receipt(self):
        c,s,b,t,law=self.fixture()
        refs=(("foreign-doc:c0","g0"),("foreign-doc:c1","g1"))
        for e,g in refs:c.observe_cue("scope","foreign-doc","actor",t.cue.identity,e,g)
        forged=replace(t,cue=Cue("actor",t.cue.identity,refs,"foreign-doc"))
        with self.assertRaisesRegex(ValueError,"unqualified path cue"):s._pin(forged)
        self.assertIsInstance(s._pin(t),str)

    def test_current_step_witness_index_and_cap(self):
        c,s,b,t,law=self.fixture(); w=t.steps[0].witnesses[0]
        c.witnesses.by_subject["scope",w.subject].remove(w.witness)
        with self.assertRaisesRegex(ValueError,"bounded current step"):s._pin(t)
        c,s,b,t,law=self.fixture(); w=t.steps[0].witnesses[0]
        for i in range(63):
            c.witnesses.apply(WitnessEvent("scope",f"extra:{i}",w.subject,f"new:{i}",f"g:{i}",-1,"append",w.claims))
        self.assertEqual(len(c.witnesses.by_subject["scope",w.subject]),65)
        with self.assertRaisesRegex(ValueError,"bounded current step"):s._pin(t)

    def test_historical_direct_inventory_growth_quarantines(self):
        c,s,b,t,law=self.fixture(); s.fit(*self.enroll(c,s,b)); w=b[0][3][0].steps[0].witnesses[0]
        epoch=c.epochs["scope"]
        for i in range(63):
            c.witnesses.apply(WitnessEvent("scope",f"extra:{i}",w.subject,f"new:{i}",f"g:{i}",-1,"append",w.claims))
        self.assertEqual(c.epochs["scope"],epoch)
        with self.assertRaisesRegex(ValueError,"source dependency revoked"):s.issue(t,np.eye(8)[:1],tick=20)
        self.assertTrue(s._quarantined);self.assertIsNone(s._bank)

if __name__=="__main__":unittest.main()
