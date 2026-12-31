import unittest
from experiments.knowledge_core_unification.purple_vsa2_context_consensus_p125.multi import parse_context
class ParseTests(unittest.TestCase):
    def test_marker_limit(self):
        marker=("M",);join=("J",);markers=((marker,"domain"),);connectors=(join,)
        a=tuple(z for i in range(8) for z in (("M",) if i==0 else ("J","M")))
        p=parse_context(a,markers,connectors)
        self.assertEqual(len(p),1);self.assertEqual(len(p[0]),8)
        self.assertEqual({q[0] for q in p[0]},{"domain"})
        self.assertEqual(parse_context(a+join+marker,markers,connectors),())
    def test_ambiguity_and_unknown(self):
        # Same semantic label, different boundaries still ambiguous.
        markers=((("A",),"d"),(("A","J","B"),"d"),(("B",),"d"))
        self.assertEqual(len(parse_context(("A","J","B"),markers,(("J",),))),2)
        self.assertEqual(parse_context(("A","X","B"),markers,(("J",),)),())
        self.assertEqual(parse_context(("A","J"),markers,(("J",),)),())
