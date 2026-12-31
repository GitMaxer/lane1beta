import unittest
from dataclasses import replace
from .active_source_discovery import plan_missing_sources,verify_plan
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
class TestDiscovery(unittest.TestCase):
    def test_only_observed_frontier(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r',),345,1024,packed=True,packed_popcount=True)
        s=[RelationSource.observe('0','a'*64,[('r','3')]),RelationSource.observe('1','b'*64,[('r','3')]),RelationSource.observe('2','c'*64,[('r','4')])]
        o=TypedRelationComposition(a,s,prepared_prefix=True);p=o.pin();qs=tuple((str(i),('r','r')) for i in range(3));plan=plan_missing_sources(o,qs,expected_pin=p)
        self.assertEqual([x.subject for x in plan.ranked],['3','4']);self.assertEqual(plan.ranked[0].immediate_query_gain,2);self.assertTrue(verify_plan(o,plan,expected_pin=p));self.assertFalse(verify_plan(o,replace(plan,execution_permitted=True),expected_pin=p))
        q=o.admit_source(RelationSource.observe('3','d'*64,[('r','5')]),expected_pin=p);self.assertFalse(verify_plan(o,plan,expected_pin=q));self.assertIsNone(plan_missing_sources(o,qs,expected_pin=p));self.assertEqual([x.subject for x in plan_missing_sources(o,qs,expected_pin=q).ranked],['4'])
