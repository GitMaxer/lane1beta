import unittest
from dataclasses import FrozenInstanceError,replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_context_sense_p124.sense import (
    Evidence,SenseMemory,Compiled,validate_lanes)
from experiments.knowledge_core_unification.purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit

def pin(x):return sha256(str(x).encode()).hexdigest()
def evidence(i,a,b,c):return Evidence(pin(i),"g-"+str(i),a,b,c)

class SenseTests(unittest.TestCase):
    def setUp(self):
        self.m=SenseMemory()
        self.rows=[]
        for i,(a,b,c) in enumerate((("x","d1","s1"),("x","d2","s2"),("y","d1","s3"),("y","d2","s4"))):
            for j in range(2):
                r=evidence(2*i+j,a,b,c);self.rows.append(r)
                self.m=self.m.write(r,expected_digest=self.m.digest)
    def test_numeric_local_conflict_revoke(self):
        for width in (256,512):
            a=Compiled(self.m,width,7001)
            for x,y,z in (("x","d1","s1"),("x","d2","s2"),("y","d1","s3"),("y","d2","s4")):
                self.assertEqual(a.read(x,y),("candidate_only",z))
            bad=evidence(20,"x","d1","s2")
            m=self.m.write(bad,expected_digest=self.m.digest);b=Compiled(m,width,7001)
            self.assertEqual(b.read("x","d1"),("conflict",None))
            self.assertEqual(b.read("x","d2"),("candidate_only","s2"))
            self.assertEqual(b.read("y","d1"),("candidate_only","s3"))
            self.assertEqual(b.theta,a.theta)
            r=m.revoke(bad.source,bad.revision,expected_digest=m.digest)
            c=Compiled(r,width,7001)
            np.testing.assert_array_equal(a.vector,c.vector)
            self.assertEqual(c.read("x","d1"),("candidate_only","s1"))
            self.assertNotEqual(c.pin,a.pin)
            with self.assertRaises(ValueError):c.vector.setflags(write=True)
            with self.assertRaises(FrozenInstanceError):c.width=64
    def test_cas_revision_source_alias(self):
        r=self.rows[0]
        self.assertIs(self.m.write(r,expected_digest=self.m.digest,expected_prior=0),self.m)
        with self.assertRaises(ValueError):self.m.write(r,expected_digest="0"*64)
        with self.assertRaises(ValueError):self.m.write(replace(r,source=pin("foreign")),expected_digest=self.m.digest)
        m=self.m.write(replace(r,revision=1,sense="s2"),expected_digest=self.m.digest,expected_prior=0)
        self.assertEqual(m.support("x","d1"),("conflict",None))
        with self.assertRaises(ValueError):replace(r,origin="inferred")
        dead=self.m.revoke(r.source,r.revision,expected_digest=self.m.digest)
        with self.assertRaises(ValueError):dead.write(r,expected_digest=dead.digest)
    def test_cross_lane_alias_rejected(self):
        x=tuple([1.]+[0.]*63);left=tuple([0.,1.]+[0.]*62);right=tuple([0.,0.,1.]+[0.]*61)
        g=fit(tuple(Pair("p-"+str(i),pin("a"+str(i)),pin("b"+str(i)),(x,),(left,x,right),0,1) for i in range(2)))
        lex=Memory().write(Observation(g.sources[0],"independent","predicate",(x,),"x"),expected_digest=Memory().digest)
        with self.assertRaises(ValueError):validate_lanes(g,lex,Memory(),Memory(),self.m)
        lex=Memory().write(Observation(pin("new"),"independent","predicate",(x,),"x"),expected_digest=Memory().digest)
        validate_lanes(g,lex,Memory(),Memory(),self.m)
