import unittest
from hashlib import sha256
from experiments.knowledge_core_unification.purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence as Sense,Compiled
from experiments.knowledge_core_unification.purple_vsa2_domain_alias_p139.alias import AliasMemory,Evidence,Aware
def pin(x):return sha256(str(x).encode()).hexdigest()
class AliasTests(unittest.TestCase):
    def test_domain_and_conflict(self):
        m=SenseMemory()
        for i,(d,s) in enumerate((("contact","call"),("name","named"))):
            for j in range(2):
                k=f"{i}-{j}";r=Sense(pin(k),"s"+k,"called",d,s)
                m=m.write(r,expected_digest=m.digest)
        a=AliasMemory()
        for j in range(2):
            r=Evidence(pin("a"+str(j)),pin("b"+str(j)),"g"+str(j),"phoned","contact","called")
            a=a.write(r,expected_digest=a.digest)
        B=Compiled(m,512,1234);v=Aware(B,a)
        self.assertEqual(v.read("phoned","contact"),("candidate_only","call"))
        self.assertEqual(v.read("phoned","name"),("unknown_sense",None))
        self.assertEqual(v.read("called","name"),("candidate_only","named"))
        bad=Evidence(pin("wrong-a"),pin("wrong-b"),"bad","phoned","contact","other")
        b=a.write(bad,expected_digest=a.digest);self.assertEqual(Aware(B,b).read("phoned","contact"),("alias_conflict",None))
        c=b.revoke("bad",0,expected_digest=b.digest);self.assertEqual(Aware(B,c).read("phoned","contact"),("candidate_only","call"))
        with self.assertRaises(ValueError):c.write(bad,expected_digest=c.digest)
        # no chain to phoned when only called has independently witnessed sense
        for j in range(2):
            e=Evidence(pin("c"+str(j)),pin("d"+str(j)),"chain"+str(j),"rang","contact","phoned")
            c=c.write(e,expected_digest=c.digest)
        self.assertEqual(Aware(B,c).read("rang","contact"),("alias_target_unqualified",None))
