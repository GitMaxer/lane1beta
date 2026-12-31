import unittest
from dataclasses import replace
from .active_source_lookahead import plan_lookahead,verify_lookahead
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
class TestLookahead(unittest.TestCase):
    def test_completes_joint_frontier(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r',),346,1024,packed=True,packed_popcount=True)
        s=[RelationSource.observe(str(i),'a'*64,[('r','3'),('r','4')]) for i in range(3)]
        s.append(RelationSource.observe('8','b'*64,[('r','9')]))
        o=TypedRelationComposition(a,s,prepared_prefix=True);p=o.pin();qs=tuple((str(i),('r','r')) for i in (0,1,2,8));plan=plan_lookahead(o,qs,expected_pin=p,horizon=2)
        self.assertEqual(set(plan.subjects),{'3','4'});self.assertEqual(plan.estimated_frontiers_resolved,3);self.assertTrue(verify_lookahead(o,plan,expected_pin=p));self.assertFalse(verify_lookahead(o,replace(plan,execution_permitted=True),expected_pin=p))
        n=o.admit_source(RelationSource.observe('3','c'*64,[('r','5')]),expected_pin=p);self.assertFalse(verify_lookahead(o,plan,expected_pin=n))
