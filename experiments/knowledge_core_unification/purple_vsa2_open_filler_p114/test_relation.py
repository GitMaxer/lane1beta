import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_open_filler_p114.relation import Evidence,RelationMemory,read
from experiments.knowledge_core_unification.purple_vsa2_compositional_source_p113.composition import Memory,Observation
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt

def p(i):return tuple(np.eye(64)[i])
def sha(i):return f"{i:064x}"
def obs(i,k,v,l):return Observation(sha(i),f"g{i}",k,v,l)
def evidence(i,fill,rel="transfer",actor=0):return Evidence(sha(i),f"g{i}",rel,actor,(p(10),p(fill),p(11)),(p(fill),))

class RelationTests(unittest.TestCase):
    def setup(self):
        old=RelationMemory();m=old.write((evidence(1,1),evidence(2,2)),expected_digest=old.digest)
        anchors=Memory()
        for x in (obs(10,"predicate",(p(3),),"obj"),obs(11,"predicate",(p(3),),"obj"),obs(12,"scope",(p(4),),"plain"),obs(13,"scope",(p(4),),"plain")):
            anchors=anchors.write(x,expected_digest=anchors.digest)
        v=np.array([p(21),p(10),p(3),p(11),p(22),p(4)])
        s=((0,1),(4,5));r=ContextReceipt.from_observation("plain",sha(100),v,s)
        return m,anchors,v,s,r
    def test_composed_object_and_context(self):
        m,a,v,s,r=self.setup()
        q=read(m,a,v,s,r,expected_relation=m.digest,expected_anchor=a.digest,expected_source=r.source_sha)
        self.assertEqual((q.relation,q.actor,q.filler),("transfer",0,"obj"))
        self.assertFalse(q.fact_authority)
        self.assertFalse(q.execution_permitted)
        r2=replace(r,origin="inferred")
        self.assertEqual(read(m,a,v,s,r2,expected_relation=m.digest,expected_anchor=a.digest,expected_source=r.source_sha).status,
                         "independent_context_required")
    def test_conflict_revoke_and_group_independence(self):
        m,a,v,s,r=self.setup()
        n=m.write((evidence(3,1,"other",1),),expected_digest=m.digest)
        self.assertFalse(n.patterns())
        q=n.revoke(sha(3),expected_digest=n.digest)
        self.assertEqual(q.patterns(),m.patterns())
        with self.assertRaises(ValueError):q.write((evidence(3,2),),expected_digest=q.digest)
        with self.assertRaises(ValueError):m.write((replace(evidence(4,3),group="g1"),),expected_digest=m.digest)
        with self.assertRaises(ValueError):m.write((evidence(4,3),),expected_digest="wrong")
    def test_single_filler_does_not_qualify_variable(self):
        old=RelationMemory();m=old.write((evidence(1,1),evidence(2,1)),expected_digest=old.digest)
        self.assertFalse(m.patterns())

if __name__=="__main__":unittest.main()
