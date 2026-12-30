import unittest
from collections import Counter
import numpy as np
from crossed_v7 import *
class TestCrossedV7(unittest.TestCase):
    def test_exact_families_role_query_and_novel_core(self):
        rows=inventory('mass')
        self.assertEqual(len(rows),912)
        c=certificate(rows)
        self.assertEqual(c['splits'],{'fit':256,'cal':256,'heldout':400})
        for v in c['nearest_core'].values():
            self.assertEqual(v['known_relation_paraphrase']['exact_core_collisions'],64)
            for k,x in v.items():
                if k!='known_relation_paraphrase':self.assertEqual(x['exact_core_collisions'],0);self.assertGreater(x['min_l2'],0)
    def test_independent_known_ref_groups_and_held_pair(self):
        r=inventory('identity')
        tr=[s for s in r if s.split in ('fit','cal')]
        refs={k:{x for s in tr if s.split==k for x in pair_group(s.raw)}for k in ('fit','cal')}
        self.assertFalse(refs['fit']&refs['cal'])
        for k in ('fit','cal'):
            a={x for s in tr if s.split==k and s.window==0 for x in pair_group(s.raw)}
            b={x for s in tr if s.split==k and s.window==1 for x in pair_group(s.raw)}
            self.assertEqual(len(a),4);self.assertEqual(len(b),4);self.assertFalse(a&b)
        tp={pair_group(s.raw)for s in tr}
        for s in r:
            if s.category=='new_ordered_role_pair':
                self.assertNotIn(pair_group(s.raw),tp);self.assertTrue(set(pair_group(s.raw))<=refs['fit']|refs['cal'])
    def test_teacher_literal_target_and_hidden_badge(self):
        for task in ('identity','mass','kind','texture'):
            for s in inventory(task)[::13]:
                t=teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry')
                if t.source_span:
                    a,b=t.source_span;self.assertEqual(s.raw[a:b].decode(),t.response);self.assertTrue(t.requires_learned_rule)
                else:self.assertEqual(t.provenance,'unknown_ref_geometry_only')
        s=inventory('badge')[0];t=teacher(s.raw);self.assertIsNone(t.response)
        self.assertEqual(t.provenance,'hidden_arbitrary_badge_not_identifiable')
        ref=t.queried_ref
        self.assertIsNone(teacher(s.raw,qualified_badges={ref:('gold','bad')}).response)
        q=teacher(s.raw,qualified_badges={ref:('gold','a'*64)})
        self.assertEqual(q.response,'gold');self.assertTrue(q.requires_independent_component)
        self.assertIsNone(teacher(s.raw,unknown_ref=True,qualified_badges={ref:('gold','a'*64)}).response)
    def test_fact_composition_component_seen_same_context(self):
        r=inventory('mass');tr=[s for s in r if s.split in ('fit','cal')]
        seen={c for s in tr for c in observed_components(s.raw)}
        relation={relation_key(s.raw)for s in tr}
        for s in r:
            if s.category=='new_fact_composition':
                self.assertTrue(all(c in seen for c in observed_components(s.raw)));self.assertNotIn(relation_key(s.raw),relation)
            if s.category.startswith('new_verified_attribute'):
                self.assertTrue(any(c not in seen for c in observed_components(s.raw)))
    def test_parser_refuses_unknown_and_duplicate_ref(self):
        s=inventory()[0]
        self.assertIsNone(parse(s.raw+b' extra'))
        f=parse(s.raw);a,b=f.canonical
        self.assertIsNone(parse(s.raw.replace(b.identity.text(s.raw).encode(),a.identity.text(s.raw).encode())))
    def test_pilot_explicit_smaller_no_second_window(self):
        c=certificate(inventory('identity',pilot=True),seeds=(3713,))
        self.assertEqual(c['rows'],336)
        self.assertEqual(c['splits']['fit'],64);self.assertEqual(c['splits']['cal'],64)
        self.assertTrue(all(s.window==0 for s in inventory(pilot=True)if s.split in ('fit','cal')))
if __name__=='__main__':unittest.main()
