import unittest
from hashlib import sha256
from experiments.knowledge_core_unification.purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence
from experiments.knowledge_core_unification.purple_vsa2_sense_pages_p133.pages import Paged,CAP
class Tests(unittest.TestCase):
    def test_partition_and_conflict(self):
        m=SenseMemory()
        for i in range(24):
            for j in range(2):
                k=f"{i}-{j}";e=Evidence(sha256(k.encode()).hexdigest(),"g"+k,"lex"+str(i),"domain","sense"+str(i))
                m=m.write(e,expected_digest=m.digest)
        p=Paged(m,512,1001)
        self.assertEqual(len(p.directory),24)
        self.assertTrue(all(len(c.keys)<=CAP for _,_,c in p.pages))
        self.assertTrue(all(p.read("lex"+str(i),"domain")[1]=="sense"+str(i) for i in range(24)))
        e=Evidence("f"*64,"bad","lex0","domain","sense1")
        q=Paged(m.write(e,expected_digest=m.digest),512,1001)
        self.assertEqual(q.read("lex0","domain"),("conflict",None))
        self.assertTrue(all(q.read("lex"+str(i),"domain")==p.read("lex"+str(i),"domain") for i in range(1,24)))
        self.assertEqual(q.read("lex0","unknown"),("unknown_sense",None))
