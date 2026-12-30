"""Exact source-pinned upstream integration contract; invoke with two file args."""
import importlib.util
import sys
import unittest
from pathlib import Path
from hashlib import sha256
import numpy as np
from multimodal import Packet,View,TypingCore,LABELS
from benchmark import world,PRIMARY
from atlas_bridge import packet_bytes,ProposalView

PINS={"typed_atlas":"19b54cf735a36c3ed265e7ee946a9e3a1d06731fa476d5765e7afd88e5687e13",
      "typed_view":"28e45f0df3945e3bb861913d074dcb2196df30f7ba835b6042181e8373a63945"}

def load(name,path):
    p=Path(path)
    if sha256(p.read_bytes()).hexdigest()!=PINS[name]:raise RuntimeError("unreviewed upstream atlas/view bytes")
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)

class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,test,_=world(8209);cls.typing=TypingCore(rows);cls.views=test[0][1]
    def setUp(self):
        from knowledge_core import KnowledgeCore
        from test_knowledge_core import cue,row
        from typed_atlas import Atlas,Owner,CategorySpec,ParameterSpec,Span,Source,IdentityWitness,Category,Parameter
        from typed_view import TypedKnowledgeView
        self.k=KnowledgeCore()
        for i in ("agent","quality","x","y"):self.k.add_anchor(i,np.ones(64))
        row(self.k,"scene","event-x",("agent","quality","x"));self.cues=(cue(self.k,"scene","agent","agent"),)
        self.o=Owner("HMCE2-bridge");self.a=Atlas(self.o,categories=(CategorySpec("pragmatics"),),
                                               parameters=(ParameterSpec("mass","float64","kg",0.,1.),))
        self.x=self.a.mint(self.o,"x");self.y=self.a.mint(self.o,"y")
        raw=b"x warning mass"
        self.pin=self.a.register(self.o,Source("identity",0,"independent-base",raw,
              (IdentityWitness(self.x,Span(0,1,b"x")),),
              (Category(self.x,"pragmatics","warning",True,Span(2,9,b"warning")),
               Parameter(self.x,"mass","kg",.2,.4,Span(10,14,b"mass")))))
        self.view=TypedKnowledgeView(self.k,self.a,self.o);self.view.bind("x",self.x,self.pin)
        self.packet=Packet("scene","event-x",self.views+(View("text",("x observed",)),))
        raw=packet_bytes(self.packet);i=raw.index(b"x observed")
        # Independently supplied explicit source record. No classifier result
        # participates in registering identity, category or numeric claims.
        self.packet_pin=self.a.register(self.o,Source("packet",0,"independent-packet",raw,(IdentityWitness(self.x,Span(i,i+1,b"x")),),()))
        self.bridge=ProposalView(self.typing,self.view)
    def read(self,p=None,pin=None):
        return self.bridge.read(p or self.packet,pin or self.packet_pin,"scene",self.cues,"object",categories=("pragmatics",),parameters=("mass",))
    def test_exact_read_only(self):
        ep=self.a.epoch;anchor=self.k.anchors.digest("x")
        r=self.read();self.assertEqual(r.status,"observed_with_candidate_typing")
        self.assertEqual(r.ukc_view.ukc_answer.identity,"x")
        self.assertEqual(r.ukc_view.categories[0][1].label("warning").status,"observed")
        self.assertEqual(r.ukc_view.parameters[0][1].compatible_interval,(.2,.4))
        self.assertEqual(ep,self.a.epoch);self.assertEqual(anchor,self.k.anchors.digest("x"))
        self.assertFalse(r.authority or r.execution_permitted)
        self.assertTrue(self.bridge.current(r,self.packet,self.packet_pin,"scene",self.cues,"object",categories=("pragmatics",),parameters=("mass",)))
    def test_forgery_and_wrong_occurrence(self):
        from dataclasses import replace
        p=replace(self.packet,occurrence="other")
        self.assertEqual(self.read(p=p).status,"unbound_occurrence")
        p=replace(self.packet,views=self.packet.views[:-1])
        self.assertEqual(self.read(p=p).status,"packet_bytes_mismatch")
        self.assertEqual(self.read(pin=replace(self.packet_pin)).status,"stale_or_foreign_source")
    def test_revocation(self):
        r=self.read();self.a.revoke(self.o,self.packet_pin)
        self.assertFalse(self.bridge.current(r,self.packet,self.packet_pin,"scene",self.cues,"object",categories=("pragmatics",),parameters=("mass",)))
        self.assertEqual(self.read().status,"stale_or_foreign_source")
        self.a.revoke(self.o,self.pin);self.assertEqual(self.read().status,"typed_binding_unavailable")
    def test_duplicate_geometry_no_authority(self):
        self.assertEqual(self.k.anchors.digest("x"),self.k.anchors.digest("y"))
        from typed_atlas import Source,IdentityWitness,Span
        raw=packet_bytes(self.packet);i=raw.index(b"x observed")
        bad=self.a.register(self.o,Source("same-vector-y",0,"unrelated",raw,(IdentityWitness(self.y,Span(i,i+1,b"x")),),()))
        self.assertEqual(self.read(pin=bad).status,"identity_packet_unbound")

if __name__=="__main__":
    if len(sys.argv)!=3:raise SystemExit("pass exact upstream typed_atlas.py and typed_view.py")
    load("typed_atlas",sys.argv[1]);load("typed_view",sys.argv[2])
    unittest.main(argv=[sys.argv[0]],verbosity=2)
