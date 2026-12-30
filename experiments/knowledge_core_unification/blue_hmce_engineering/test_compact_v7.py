import unittest
import numpy as np
from compact_v7 import *
from property_bridge_v7 import PropertyBridgeV7,PropertyConfig,law_inventory
class TestCompactV7(unittest.TestCase):
    def test_exact_balance_and_keys(self):
        c=compact_certificate();self.assertEqual(c['splits'],{'fit':24,'cal':24,'heldout':32})
        self.assertEqual(c['train_teacher_by_split'],{'fit':{'metal':12,'wood':12},'cal':{'metal':12,'wood':12}})
        self.assertEqual(c['gate_key_known_counts']['known_relation_paraphrase'],8)
        self.assertEqual(sum(c['gate_key_known_counts'].values()),8)
    def test_directions_opt_in_and_sham(self):
        rows=compact_inventory();m=DirectionV7(enabled=True,seed=3713)
        g=m.enroll([s for s in rows if s.split in ('fit','cal')])
        self.assertTrue(g['qualified'])
        for v in g['splits'].values():
            self.assertEqual(v['groups'],2);self.assertEqual(len(v['swap_pairs']),12);self.assertEqual(len(v['query_pairs']),12)
        for s in rows:
            a=m.direction(s.raw);b=m.direction(s.raw,'global_sham')
            if s.category=='unknown_ref_geometry':self.assertIsNone(a.direction);self.assertIsNone(b.direction)
            else:
                self.assertEqual(a.direction.shape,(64,));self.assertAlmostEqual(float(np.linalg.norm(a.direction)),1.,places=6)
                self.assertAlmostEqual(float(np.linalg.norm(b.direction)),1.,places=6);self.assertEqual(a.anchor_sha,b.anchor_sha)
                self.assertIsNone(a.property_residual)
                with self.assertRaises(ValueError):a.direction[0]=42
        self.assertIsNone(DirectionV7().direction(rows[0].raw).direction)
    def test_hidden_badge_plan(self):
        p=badge_component_plan();self.assertEqual(len(p['rows']),32)
        self.assertTrue(all(r['teacher_only_response']not in r['raw']for r in p['rows']))
        self.assertEqual(len({r['source_id']for r in p['rows']}),32)
        self.assertTrue(all(r['teacher_without_prior']['response']is None for r in p['relation_sources']))
        for ref in BADGES:
            self.assertEqual(sum(r['ref']==ref and r['split']=='held_direct'for r in p['rows']),2)
    def test_property_residual_separate_and_provenance(self):
        rows,held=law_inventory('contextual')
        p=PropertyBridgeV7(PropertyConfig(enabled=True))
        for w in (0,1):p.observe_window([s for s in rows if s.window==w],w)
        p.fit()
        wrong=DirectionV7(enabled=True,seed=3713)
        wrong.enroll([s for s in compact_inventory()if s.split in ('fit','cal')])
        with self.assertRaises(ValueError):wrong.attach_property(p)
        m=DirectionV7(enabled=True,seed=3713);self.assertTrue(m.enroll(rows)['qualified'])
        raw=held[0].raw;before=m.direction(raw)
        m.attach_property(p);after=m.direction(raw)
        self.assertEqual(before.direction_bytes,after.direction_bytes)
        self.assertIsNotNone(after.property_residual)
        sl=m.layout.slices();r=after.property_residual
        for k in ('identity_common','role_contrast','directed_path','query','context'):self.assertTrue(np.all(r[sl[k]]==0))
        fact=after.raw_geometry[sl['fact_common'].start:sl['fact_role'].stop]
        self.assertLessEqual(np.linalg.norm(r),.25*np.linalg.norm(fact)+1e-6)
if __name__=='__main__':unittest.main()
