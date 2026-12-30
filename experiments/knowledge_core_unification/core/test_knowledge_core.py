import unittest, numpy as np
from knowledge_core import *

def cue(k,scope,role,identity,n="q"):
    w=((f"{scope}:{n}:{role}:{identity}:a","g1"),(f"{scope}:{n}:{role}:{identity}:b","g2"))
    for e,g in w:k.observe_cue(scope,n,role,identity,e,g)
    return Cue(role,identity,w,n)

def row(core,scope,o,bindings,polarity=1,groups=("g1","g2")):
    for i,g in enumerate(groups):
        core.observe(Evidence(scope,f"{o}:{i}",o,f"w{i}",g,-1,"append",
            tuple(zip(core.roles,bindings)),polarity))

class Tests(unittest.TestCase):
    def setUp(self):
        self.k=KnowledgeCore();r=np.random.default_rng(42)
        for i in ("a","b","c","x","y","z","red","blue"):
            self.k.add_anchor(i,r.normal(size=64))
    def test_exact_and_ambiguous_and_conjunction(self):
        row(self.k,"A","e0",("a","red","x"));row(self.k,"A","e1",("a","blue","y"))
        q=(cue(self.k,"A","agent","a"),)
        self.assertEqual(self.k.query("A",q,"object").status,"ambiguous")
        a=self.k.query("A",q+(cue(self.k,"A","attribute","red"),),"object")
        self.assertEqual((a.status,a.identity),("observed","x"));self.assertFalse(a.execution_permitted)
        self.assertEqual(len(a.proof[0][1]),2)
    def test_correlated_dup_refused(self):
        row(self.k,"A","e",("a","red","x"),groups=("same","same"))
        self.assertEqual(self.k.query("A",(cue(self.k,"A","agent","a"),),"object").status,"unknown")
    def test_conflict_retract_and_replay(self):
        row(self.k,"A","e",("a","red","x"))
        orig=Evidence("A","e:0","e","w0","g1",-1,"append",tuple(zip(self.k.roles,("a","red","x"))))
        self.k.observe(Evidence("A","bad","e","w0","g1",0,"replace",tuple(zip(self.k.roles,("a","red","y")))))
        q=(cue(self.k,"A","agent","a"),)
        self.assertEqual(self.k.query("A",q,"object").status,"conflict")
        self.k.observe(orig) # historical duplicate cannot revive
        self.assertEqual(self.k.query("A",q,"object").status,"conflict")
        self.k.observe(Evidence("A","undo","e","w0","g1",1,"replace",orig.roles))
        self.assertEqual(self.k.query("A",q,"object").identity,"x")
        self.k.observe(Evidence("A","retract","e","w0","g1",2,"retract"))
        self.assertEqual(self.k.query("A",q,"object").status,"unknown")
    def test_scope_and_anchor_growth(self):
        row(self.k,"A","e",("a","red","x"));row(self.k,"B","e",("a","red","y"))
        before=self.k._scope("B");anchor=self.k.anchors.digest("a")
        self.k.add_anchor("new",np.ones(64));row(self.k,"A","new",("b","red","new"))
        self.assertIs(self.k._scope("B"),before);self.assertEqual(self.k.anchors.digest("a"),anchor)
        self.assertEqual(self.k.query("A",(cue(self.k,"A","agent","b"),),"object").identity,"new")
        self.assertEqual(self.k.query("B",(cue(self.k,"B","agent","new"),),"object").status,"unknown")
        with self.assertRaises(ValueError):self.k.add_anchor("a",np.ones(64))
    def test_weak_alternative_and_negative(self):
        row(self.k,"A","e",("a","red","x"));row(self.k,"A","weak",("a","red","y"),groups=("duplicate","duplicate"))
        self.assertEqual(self.k.query("A",(cue(self.k,"A","agent","a"),),"object").status,"insufficient_evidence")
        row(self.k,"B","negative",("b","red","x"),polarity=-1)
        self.assertEqual(self.k.query("B",(cue(self.k,"B","agent","b"),),"object").status,"observed_negative")
        row(self.k,"B","positive",("b","red","x"))
        self.assertEqual(self.k.query("B",(cue(self.k,"B","agent","b"),),"object").status,"conflict")
    def test_geometry_no_authority(self):
        row(self.k,"A","e",("a","red","x"));row(self.k,"A","f",("b","blue","y"))
        t=self.k.tensor_candidate("A",{"agent":self.k.anchors.code("a")},"object")
        self.assertEqual(t.status,"candidate_only");self.assertIsNone(t.identity);self.assertFalse(t.direction)
        a=self.k.query("A",(Cue("agent","a",(("s","g"),)),),"object")
        self.assertEqual(a.status,"candidate_only");self.assertFalse(a.direction)
    def test_paths_rebind_and_conflicted(self):
        row(self.k,"A","e",("a","red","b"));row(self.k,"B","f",("b","blue","c"))
        p=self.k.observed_path(cue(self.k,"A","agent","a"),[("A","agent","object"),("B","agent","object")])
        self.assertEqual((p.status,p.identity),("observed_path","c"));self.assertEqual(len(p.proof),2)
        q=self.k.observed_path(cue(self.k,"B","agent","a"),[("B","agent","object"),("A","agent","object")])
        self.assertEqual(q.status,"unknown")
    def test_repeated_id_different_roles_and_unicode_opaque(self):
        row(self.k,"A","repeat",("a","red","a"))
        a=self.k.query("A",(cue(self.k,"A","agent","a"),),"object")
        self.assertEqual(a.identity,"a")
        self.k.add_anchor("Straße",np.ones(64));self.k.add_anchor("Strasse",np.ones(64))
        self.assertNotEqual(self.k.anchors.index("Straße"),self.k.anchors.index("Strasse"))
    def test_unregistered_rebound_receipt_and_mixed_query_refuse(self):
        row(self.k,"A","e",("a","red","x"));row(self.k,"A","f",("b","blue","y"))
        c=cue(self.k,"A","agent","a","q0")
        forged=Cue("agent","b",c.witnesses,c.query_id)
        self.assertEqual(self.k.query("A",(forged,),"object").status,"candidate_only")
        mixed=cue(self.k,"A","attribute","red","other")
        self.assertEqual(self.k.query("A",(c,mixed),"object").status,"candidate_only")
        with self.assertRaises(ValueError):self.k.observe_cue("A",c.query_id,"agent","b",c.witnesses[0][0],"g1")
    def test_source_leakage_refused(self):
        # Empty/unsupported source cannot train a transport.
        with self.assertRaises(Exception):self.k.qualify_transport({"r":("A","agent","object")},{"r":{"train":["invalid"],"cal":[]}})
