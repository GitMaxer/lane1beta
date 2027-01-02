import unittest,dataclasses
import numpy as np
from joint_c01 import *
class Tests(unittest.TestCase):
    def test_exact_source_blobs_and_binding(self):
        self.assertEqual(source_check(),36)
        self.assertEqual(BINDING.source_sha256,'68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998')
    def test_source_geometry_parity_and_scope(self):
        g=geometry_world(89231);o,f,m=compared_ranks(g,repeats=1)
        self.assertEqual(m['candidate_rows'],96)
        self.assertEqual(m['identical_lineage_rows'],96)
        self.assertEqual(m['orange_hkb_calls'],m['flat_hkb_calls'])
        for j,r in enumerate(o.results):
            self.assertEqual(set(x.anchor for x in r.candidates),set(g['sets'][j]))
        # Actual G32 must refuse inventory widening/mismatch, not discover.
        with self.assertRaises(ValueError):
            rank_context_product(g['body'],g['factors'],g['held'],g['queries'],SHARES,
                                 candidate_sets=tuple(p[:2]for p in g['sets']))
    def test_actual_revocation_refuses_chart(self):
        g=geometry_world(89249)
        factor=g['factors'][0]
        source=factor.atlas.region(factor.transform.source).point(factor.transform.fit_anchors[0]).pins[0]
        g['body'].revoke(source)
        r=rank_context_product(g['body'],g['factors'],g['union'],g['queries'],SHARES,candidate_sets=g['sets'])
        self.assertFalse(r.results[0].candidates)
        self.assertFalse(r.results[2].candidates)
        self.assertTrue(r.results[1].candidates)
    def test_complete_source_closure_and_current_pin_tamper(self):
        g=geometry_world(89261);near,changed,outside,conflict,q,laws,direct,ids,far,outer=make_logical(g,0)
        sl=g['latent_orders'][0][:5]
        for w,missing in ((changed,far),(outside,outer)):
            d,p,r=closure_read(w,q,laws,repeats=0)
            self.assertTrue(r.complete);self.assertIn(missing,d['values'])
            bad=adversarial_partial(w,q,laws,p,r,sl)
            self.assertTrue(bad['restricted_pin_rejected'])
            self.assertTrue(bad['current_pin_value_omission_refused'])
            self.assertTrue(bad['current_pin_tree_omission_refused'])
            low,_,_=closure_read(w,q,laws,cap=LOW,repeats=0)
            self.assertFalse(low['complete']);self.assertEqual(low['values'],())
    def test_conflict_never_upgrades_from_shortlist(self):
        g=geometry_world(89269);normal,changed,outside,conflict,q,laws,direct,ids,far,outer=make_logical(g,0)
        sl=g['latent_orders'][0][:5]
        full,r=direct_read(conflict,q,direct,repeats=0)
        self.assertEqual(full['answer_status'],'map_conflict')
        narrow,_=direct_read(restricted(conflict,sl),q,direct,repeats=0)
        self.assertEqual(narrow['answer_status'],'supported')
        low,_=direct_read(conflict,q,direct,cap=10,repeats=0)
        self.assertEqual(low['status'],'deferred');self.assertEqual(low['values'],())
    def test_end_to_end_detached(self):
        a=campaign((89303,),repeats=1)['summary']
        self.assertEqual(a['full_verifier_equal_arms'],48)
        self.assertEqual(a['low_cap_unresolved'],24)
        self.assertEqual(a['current_pin_omission_refused'],12)
        self.assertEqual(a['current_pin_tree_omission_refused'],12)
        self.assertEqual(a['exact_logical_counters'],a['flat_logical_counters'])
        self.assertEqual(a['exact_logical_counters'],a['orange_logical_counters'])
if __name__=='__main__':unittest.main()
