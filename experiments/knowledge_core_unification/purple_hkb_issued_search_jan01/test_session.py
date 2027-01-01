import unittest
from dataclasses import replace
from unittest.mock import patch
from ..purple_hkb_public_interface_jan01.test_interface import boot,key,add
from ..purple_hkb_unified_carrier_jan01.test_bridge import compact,sample
from ..purple_hkb_public_interface_jan01.interface import Revoke
from ..hkb.body import _receipt
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..hkb.bound_world import HOME
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .session import Session

class Tests(unittest.TestCase):
 def test_exact_frames_all_five_carriers_and_policies(self):
  for i,t in enumerate(('stock','hybrid','budget','compact','flat')):
   w,b=boot(t,20371+i*6)if t in ('stock','hybrid','budget')else compact(20371+i*6,t);q,r=sample(w);cue=r[0].cue
   forms=(r,(r[0],Route(HOME,'sense','agent','patient',Field(cue.rows[:2]))),(Route(HOME,'sense','agent','patient',Field(())),),(Route(HOME,'sense','patient','agent',cue),),r+(Route(('lab','south',7),'sense','agent','patient',cue),))
   s=Session(b)
   for routes in forms:
    for policy in ({'top_k':1},{'top_k':4,'min_margin':.05},{'min_coverage':1.0,'max_score':.1},{'max_pages':1,'level_weight':.1}):
     expected=b.propose(routes,**policy);got,m=s.propose(routes,**policy);self.assertEqual(got,expected);self.assertEqual(got.wire(),expected.wire());self.assertLessEqual(m.retained_top_hits,len(routes)*max(policy.get('top_k',4),2));self.assertLessEqual(m.displayed_source_reads,m.eligible_scores)
 def test_hidden_competitor_and_top_one(self):
  for t in ('stock','compact','flat'):
   w,b=boot(t,20399)if t=='stock'else compact(20399,t);q,r=sample(w);old=Session(b);b.write(add(w));self.assertFalse(old.current());s=Session(b);got,m=s.propose(r,top_k=1);self.assertEqual(got,b.propose(r,top_k=1));self.assertEqual(got.status,'ambiguous');self.assertIsNone(got.selected);self.assertGreater(got.routes[0]['eligible'],1);self.assertEqual(m.displayed_source_reads,1);self.assertGreater(m.eligible_scores,1);b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));self.assertFalse(s.current());s=Session(b);self.assertEqual(s.propose(r,top_k=1)[0].status,'candidate_only')
 def test_graph_only_epoch_same_m_refused(self):
  for t in ('stock','compact'):
   w,b=boot(t,20401)if t=='stock'else compact(20401,t);q,r=sample(w);s=Session(b);old=s.pin;b.write((add(w)[0],));self.assertEqual(old[1:],b._state()[1:]);self.assertFalse(s.current());self.assertRaises(ValueError,s.propose,r);self.assertEqual(Session(b).propose(r)[0],b.propose(r))
 def test_live_displayed_proof_recheck_fails_closed(self):
  w,b=compact(20403);q,r=sample(w);s=Session(b);expected=b.propose(r,top_k=1);self.assertEqual(expected.status,'candidate_only')
  broken=factual(w.body,_probe(key('duplicate')))
  with patch('experiments.knowledge_core_unification.purple_hkb_issued_search_jan01.session.factual',return_value=broken):self.assertEqual(s.propose(r,top_k=1)[0].status,'interference')
 def test_source_guard_and_altered_live_page_pin(self):
  w,b=compact(20405);q,r=sample(w);s=Session(b);p=b.issued.pages[0];old=b._page_pins[id(p)];b._page_pins[id(p)]=(p,'0'*64);self.assertFalse(s.current());self.assertRaises(ValueError,s.propose,r);b._page_pins[id(p)]=old;self.assertTrue(s.current())
  with self.assertRaises(ValueError):w.body.write(add(w)[0].packet)
  self.assertFalse(s.current())
 def test_pending_budget_no_issued_candidate(self):
  w,b=boot('budget',20407,'tight');s=Session(b);self.assertEqual(b.write(add(w)).status,'source_committed_memory_pending');self.assertFalse(s.current());self.assertRaises(ValueError,Session,b)
