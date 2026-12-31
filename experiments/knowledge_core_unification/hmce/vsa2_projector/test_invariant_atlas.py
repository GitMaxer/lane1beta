import unittest
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from experiments.knowledge_core_unification.hmce.vsa2_projector.experience import Witness
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Refused

def witness(i,x,group=None):
    return Witness(group or f"g{i}",sha256(str(i).encode()).hexdigest(),"sensor","scope",x)

class InvariantTests(unittest.TestCase):
    def test_exact_equivalence_one_point_distinct_sources(self):
        x=np.ones(64);a=InvariantAtlas("atlas","scope","sensor")
        b=a.acquire([witness(1,x),witness(2,x)],[witness(3,x),witness(4,x)],[],expected_digest=a.digest())
        self.assertEqual(len(b.cells),1);r=b.read(x,"scope","sensor")
        self.assertEqual(r.status,"candidate_only");self.assertEqual(r.support,(2,2,0));self.assertFalse(r.execution_permitted)
        self.assertEqual(a.read(x,"scope","sensor").status,"unknown")
        self.assertEqual(b.read(x+1e-8,"scope","sensor").status,"unknown")
        self.assertEqual(InvariantAtlas.restore(b.snapshot()).read(x,"scope","sensor"),r)
        with self.assertRaises(Refused):
            b.acquire([witness(1,x+1)],[],[],expected_digest=b.digest())
        with self.assertRaises(Refused):
            b.acquire([witness(8,x,group="g1")],[],[],expected_digest=b.digest())
    def test_contradiction_and_revocation_preserve_identity(self):
        x=np.ones(64);a=InvariantAtlas("atlas","scope","sensor")
        b=a.acquire([witness(1,x),witness(2,x)],[witness(3,x),witness(4,x)],[],expected_digest=a.digest())
        r=b.read(x,"scope","sensor")
        c=b.acquire([],[],[witness(5,x)],expected_digest=b.digest())
        self.assertEqual(c.read(x,"scope","sensor").status,"contrast_conflict")
        d=c.revoke(witness(5,x).source_sha,expected_digest=c.digest())
        self.assertEqual(d.read(x,"scope","sensor"),r)
        e=d.revoke(witness(3,x).source_sha,expected_digest=d.digest())
        self.assertEqual(e.read(x,"scope","sensor").status,"insufficient_support")
        self.assertEqual(e.cells,b.cells)
        self.assertEqual(e.read(x,"other","sensor").status,"wrong_context")
        self.assertEqual(b.read(x,"scope","sensor"),r)
