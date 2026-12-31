import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore,Experience
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.relation_example import event
from experiments.knowledge_core_unification.hkb.contract import decode
from experiments.knowledge_core_unification.hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from experiments.knowledge_core_unification.purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding

class TestWitnessedInvariant(unittest.TestCase):
    def setUp(self):
        self.core=ExperienceCore(KnowledgeBody("test",["a","b"],{"sense":("agent","patient")}),"test",scope="home")
        self.b=InvariantBinding(InvariantAtlas("test","x","sensor"))
        self.x=tuple([1.]+[0.]*63)
    def row(self,i,revision=0,scope="home"):
        return Experience(event("e"+str(i),"g"+str(i),"a","sense","b",source="s"+str(i),scope=scope,context="x",revision=revision),
                          "sensor",self.x)
    def write(self,*rows):
        self.core.revise(tuple(r.packet for r in rows),expected_digest=self.core.digest())
    def add(self,b,*parts):
        return b.acquire(self.core,*parts,expected_atlas=b.atlas.digest(),expected_owner=self.core.digest())
    def initialized(self):
        f=(self.row(0),self.row(1));c=(self.row(2),self.row(3));self.write(*f,*c)
        return self.add(self.b,f,c,())
    def read(self,snap):
        return snap.read(self.core,self.x,"home","x","sensor")
    def test_revision_and_unrelated_mutation(self):
        b=self.initialized();s=b.refresh(self.core,expected_owner=self.core.digest());i=self.read(s).space
        self.assertIsNotNone(i)
        self.write(self.row(5))
        self.assertEqual(self.read(s).status,"stale_owner")
        s=b.refresh(self.core,expected_owner=self.core.digest())
        self.assertEqual(self.read(s).space,i)
        # Exact source ID/group with revised packet changes receipt.
        self.write(self.row(0,revision=1))
        s=b.refresh(self.core,expected_owner=self.core.digest())
        self.assertEqual(self.read(s).status,"insufficient_support")
        with self.assertRaises(ValueError):self.add(b,(self.row(0),),(),())
        with self.assertRaises(ValueError):self.add(b,(self.row(0,revision=1),),(),())
        self.assertEqual(self.core.digest(),s.owner)
    def test_cas_source_scope_duplicate(self):
        d=self.core.digest();r=self.row(0)
        with self.assertRaises(ValueError):self.add(self.b,(r,),(),())
        self.assertEqual(d,self.core.digest())
        self.write(r,self.row(1,scope="away"))
        with self.assertRaises(ValueError):self.b.acquire(self.core,(r,),(),(),expected_atlas=self.b.atlas.digest(),expected_owner=d)
        with self.assertRaises(ValueError):self.add(self.b,(self.row(1,scope="away"),),(),())
        with self.assertRaises(ValueError):self.add(self.b,(r,),(r,),())
        with self.assertRaises(ValueError):self.add(self.b,(replace(r,sensor="foreign"),),(),())
        self.assertEqual(self.b.pins,())
    def test_forged_receipt_mismatch(self):
        b=self.initialized();p=list(b.pins)
        p[0]=p[0][:3]+("0"*64,p[0][4])
        with self.assertRaises(ValueError):InvariantBinding(b.atlas,tuple(p))
        # Unsupported numerical attestations cannot establish factual truth.
        s=b.refresh(self.core,expected_owner=self.core.digest())
        self.assertFalse(self.read(s).execution_permitted)
