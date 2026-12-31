import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,read,segments
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt

def p(i):return tuple(np.eye(64)[i])
def sha(i):return f"{i:064x}"
def obs(i,kind,view,label,revision=0):return Observation(sha(i),f"g{i}",kind,view,label,revision)

class CompositionTests(unittest.TestCase):
    def setup(self):
        G=fit([Pair(f"g{i}",sha(2*i+1),sha(2*i+2),(p(i),),(p(10),p(i),p(11)),0,1) for i in (0,1)])
        M=Memory()
        for r in (obs(10,"predicate",(p(3),),"novel"),obs(11,"predicate",(p(3),),"novel"),
                  obs(12,"scope",(p(4),),"reported"),obs(13,"scope",(p(4),),"reported")):
            M=M.write(r,expected_digest=M.digest)
        tokens=np.array([p(21),p(10),p(3),p(11),p(22),p(4)])
        s=((0,1),(4,5));r=ContextReceipt.from_observation("reported",sha(100),tokens,s)
        return G,M,tokens,s,r
    def test_composed_and_receipt(self):
        G,M,t,s,r=self.setup()
        q=read(G,M,t,s,r,expected_grammar=G.digest,expected_memory=M.digest,expected_source=r.source_sha)
        self.assertEqual((q.role,q.predicate,q.scope),(1,"novel","reported"))
        self.assertFalse(q.fact_authority)
        self.assertFalse(q.execution_permitted)
        r2=replace(r,origin="inferred")
        self.assertEqual(read(G,M,t,s,r2,expected_grammar=G.digest,expected_memory=M.digest,expected_source=r.source_sha).status,
                         "independent_context_required")
        t2=t.copy();t2[0]=p(23)
        self.assertEqual(read(G,M,t2,s,r,expected_grammar=G.digest,expected_memory=M.digest,expected_source=r.source_sha).status,
                         "source_view_mismatch")
    def test_conflict_revoke_and_no_grammar_forgery(self):
        G,M,t,s,r=self.setup()
        q=obs(14,"predicate",(p(3),),"conflict")
        N=M.write(q,expected_digest=M.digest)
        self.assertIsNone(N.read("predicate",(p(3),)))
        N=N.revoke(q.source,0,expected_digest=N.digest)
        self.assertEqual(N.read("predicate",(p(3),)),"novel")
        with self.assertRaises(ValueError):N.write(q,expected_digest=N.digest)
        with self.assertRaises(ValueError):M.write(obs(15,"predicate",(p(3),),"novel"),expected_digest="wrong")
        forged=replace(G,rules=tuple(replace(x,actor=1-x.actor) for x in G.rules))
        self.assertFalse(forged.current)
        self.assertEqual(read(forged,M,t,s,r,expected_grammar=forged.digest,expected_memory=M.digest,
                              expected_source=r.source_sha).status,"foreign_or_stale")

if __name__=="__main__":unittest.main()
