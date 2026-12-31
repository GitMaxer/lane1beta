import unittest
from hashlib import sha256
from experiments.knowledge_core_unification.purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence
from experiments.knowledge_core_unification.purple_vsa2_stable_sense_pages_p134.stable import Stable
class StableTests(unittest.TestCase):
    def grow(self,m,start,end):
        for i in range(start,end):
            for j in range(2):
                k=f"{i}-{j}";r=Evidence(sha256(k.encode()).hexdigest(),"g"+k,"lex"+str(i),"domain","sense"+str(i))
                m=m.write(r,expected_digest=m.digest)
        return m
    def test_append_and_conflict(self):
        for reserve in (False,True):
            m=self.grow(SenseMemory(),0,8);a=Stable.compile(m,512,1234,reserve)
            n=self.grow(m,8,24);b=Stable.compile(n,512,1234,reserve,a)
            self.assertEqual(b.layout[:len(a.layout)],a.layout)
            self.assertEqual(tuple(p.pin for p in b.pages[:len(a.pages)]),tuple(p.pin for p in a.pages))
            self.assertTrue(all(b.read("lex"+str(i),"domain")[1]=="sense"+str(i) for i in range(24)))
            e=Evidence("f"*64,"bad","lex0","domain","sense1")
            c=Stable.compile(n.write(e,expected_digest=n.digest),512,1234,reserve,b)
            self.assertEqual(c.layout,b.layout);self.assertEqual(c.read("lex0","domain"),("conflict",None))
            self.assertTrue(all(c.read("lex"+str(i),"domain")==b.read("lex"+str(i),"domain") for i in range(1,24)))
            with self.assertRaises(ValueError):Stable.compile(n,256,1234,reserve,b)
