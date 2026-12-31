import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore,Experience
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.relation_example import event
from experiments.knowledge_core_unification.hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from experiments.knowledge_core_unification.purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding
from experiments.knowledge_core_unification.purple_vsa2_invariant_persistence_p123.persist import PersistentBinding

class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.core=ExperienceCore(KnowledgeBody("test",["a","b"],{"sense":("agent","patient")}),"test",scope="home")
        self.before=self.core.snapshot()
        self.x=tuple([1.]+[0.]*63)
        self.rows=tuple(self.row(i) for i in range(4))
        self.core.revise(tuple(r.packet for r in self.rows),expected_digest=self.core.digest())
        b=InvariantBinding(InvariantAtlas("test","x","sensor"))
        self.b=b.acquire(self.core,self.rows[:2],self.rows[2:],(),expected_owner=self.core.digest(),expected_atlas=b.atlas.digest())
        self.p=PersistentBinding.seal(self.core,self.b,expected_owner=self.core.digest())
    def row(self,i,revision=0):
        return Experience(event("e"+str(i),"g"+str(i),"a","sense","b",source="s"+str(i),scope="home",context="x",revision=revision),
                          "sensor",self.x)
    def refresh(self):
        a=self.p.refresh(self.core,expected_owner=self.core.digest())
        b=self.b.refresh(self.core,expected_owner=self.core.digest())
        self.assertEqual(a.atlas.snapshot(),b.atlas.snapshot())
        return a
    def test_restore_revision_and_unrelated(self):
        s=self.refresh();i=s.read(self.core,self.x,"home","x","sensor").space;self.assertIsNotNone(i)
        self.core.revise((self.row(4).packet,),expected_digest=self.core.digest())
        self.assertEqual(s.read(self.core,self.x,"home","x","sensor").status,"stale_owner")
        self.assertEqual(self.refresh().read(self.core,self.x,"home","x","sensor").space,i)
        self.core.revise((self.row(0,1).packet,),expected_digest=self.core.digest())
        self.assertEqual(self.refresh().read(self.core,self.x,"home","x","sensor").status,"insufficient_support")
        copy=ExperienceCore.restore(self.core.snapshot())
        p=PersistentBinding.restore(self.p.snapshot(),copy,expected_owner=copy.digest())
        self.assertEqual(p.refresh(copy,expected_owner=copy.digest()).atlas.snapshot(),self.refresh().atlas.snapshot())
    def test_foreign_lineage_and_forged_receipt(self):
        other=ExperienceCore.restore(self.before)
        other.revise(tuple(r.packet for r in reversed(self.rows)),expected_digest=other.digest())
        with self.assertRaises(ValueError):PersistentBinding.restore(self.p.snapshot(),other,expected_owner=other.digest())
        pins=list(self.b.pins);pins[0]=pins[0][:4]+("a"*64,)
        fake=InvariantBinding(self.b.atlas,tuple(pins))
        with self.assertRaises(ValueError):PersistentBinding.seal(self.core,fake,expected_owner=self.core.digest())
        with self.assertRaises(ValueError):PersistentBinding.restore(self.p.snapshot().replace(b"binding.v1",b"binding.v2"),self.core,expected_owner=self.core.digest())
        with self.assertRaises(ValueError):self.p.refresh(self.core,expected_owner="0"*64)
    def test_future_receipt_and_bulk_revoke(self):
        extra=self.row(4);self.core.revise((extra.packet,),expected_digest=self.core.digest())
        b=self.b.acquire(self.core,(extra,),(),(),expected_owner=self.core.digest(),expected_atlas=self.b.atlas.digest())
        fake=replace(self.p,binding=b)
        with self.assertRaises(ValueError):fake.refresh(self.core,expected_owner=self.core.digest())
        _,body=self.core.views()
        pins=tuple(_receipt(body._active["s"+str(i)][0]) for i in (0,1,2))
        self.core.revise(revocations=pins,expected_digest=self.core.digest())
        a=self.refresh();self.assertEqual(len(a.atlas.revoked),3)
        self.assertEqual(a.read(self.core,self.x,"other","x","sensor").status,"wrong_scope")
