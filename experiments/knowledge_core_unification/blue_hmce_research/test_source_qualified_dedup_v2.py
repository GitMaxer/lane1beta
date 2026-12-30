import unittest,copy
from pathlib import Path
from test_source_qualified_dedup import ActualMethodFixture,ledger,SOURCE,PACKET
from source_qualified_dedup_v2 import v2_source_receipt,verify_offline_inventory,optional_dedup_scope_v2,G13cV2Scope
from source_protocol_common import OfflineBPE
class Tests(unittest.TestCase):
 def test_exact_packet_receipt_all48(self):
  x=[v2_source_receipt(r)for r in PACKET['rows']];self.assertEqual(len(x),48);self.assertEqual(len({r['receipt_sha']for r in x}),48);self.assertTrue(all(r['events'][0]['clause']['end']<r['events'][1]['clause']['start'] for r in x));self.assertTrue(all(e['standalone_label_sites']for r in x for e in r['events']))
 def test_exact_offline_independent_mapping(self):
  p=Path('/tmp/lane1-ask-assets/data/gpt2');b=OfflineBPE(p/'vocab.json',p/'merges.txt');z=verify_offline_inventory(PACKET['rows'],b);self.assertEqual(z['source_count'],48)
 def test_adversarial_span_occurrence_hash_and_order_refusal(self):
  def changes():
   yield lambda q:q['events'][0]['label'].__setitem__('start',q['events'][0]['label']['start']+1)
   yield lambda q:q['events'][0]['label'].__setitem__('end',q['events'][0]['label']['end']+1)
   yield lambda q:q['events'][0]['label'].__setitem__('literal',q['events'][1]['label']['literal'])
   yield lambda q:q['events'][0]['label'].__setitem__('sites',q['events'][1]['label']['sites'])
   yield lambda q:q['events'][0]['label'].__setitem__('ids',q['events'][1]['label']['ids'])
   yield lambda q:q['events'][0]['span'].__setitem__('end',q['events'][0]['span']['end']-1)
   yield lambda q:q['events'][0]['span'].__setitem__('sites',q['events'][0]['span']['sites'][::-1])
   yield lambda q:q['events'][0]['span'].__setitem__('ids',q['events'][0]['span']['ids'][::-1])
   yield lambda q:q['events'][0]['standalone_expected_bpe'].__setitem__('ids_sha','0'*64)
   yield lambda q:q['events'][0]['standalone_expected_bpe']['pieces_b64'].__setitem__(0,'AAAA')
   yield lambda q:q['events'][0]['standalone_expected_bpe']['bounds'].__setitem__(0,[0,100])
   yield lambda q:q['events'].reverse()
   yield lambda q:q['events'][0]['participants']['sender']['ref'].__setitem__('start',0)
   yield lambda q:q['query']['marker'].__setitem__('sites',[])
   yield lambda q:q['bpe'].__setitem__('ids_sha','0'*64)
  for modify in changes():
   s=copy.deepcopy(SOURCE);modify(s)
   with self.assertRaises((RuntimeError,ValueError)):v2_source_receipt(s)
 def test_unqualified_never_installs_hook_and_valid_policy_unchanged(self):
  c=ActualMethodFixture(SOURCE);l=ledger(SOURCE);logs=[];q=copy.deepcopy(SOURCE);q['events'][0]['label']['start']+=1
  with optional_dedup_scope_v2(c,q,l,logs.append)as w:self.assertIsNone(w);self.assertNotIn('compute_clause_attractor_poles',vars(c))
  self.assertEqual(logs[0]['stage'],'g13c_v2_no_scope');logs=[]
  with G13cV2Scope(c,SOURCE,l,logs.append,'source_qualified').scope()as w:q,dec=c.run();self.assertEqual(len(q),2);self.assertTrue(w.prepared)
  self.assertEqual(logs[0]['stage'],'g13c_v2_source_span');self.assertEqual(logs[0]['receipt'],v2_source_receipt(SOURCE))
if __name__=='__main__':unittest.main()
