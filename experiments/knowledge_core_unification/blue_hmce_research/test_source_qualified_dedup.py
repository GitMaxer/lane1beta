import unittest,types,copy
import torch
from test_chronology_native_bridge import FakeCore,SOURCE,PACKET,Flat
from source_qualified_dedup import G13cScope,source_keys,EventLedger,FIXED_CONTROL,optional_dedup_scope
class ActualMethodFixture(FakeCore):
 """Pinned native candidate-loop, actual native preparation/decoder; simulated cleanup and physical calls."""
 compute_clause_attractor_poles=Flat.compute_clause_attractor_poles
 CONTENT_STOP=Flat.CONTENT_STOP
 def __init__(self,s,bad=None,cos=.96):
  super().__init__(s,bad);a=torch.eye(64)[0];b=cos*a+(1-cos*cos)**.5*torch.eye(64)[1];self.dendritic_plateau_readout.w_ca3_attractors=torch.stack([a,b,torch.eye(64)[2]])
  self.dialogue_state=types.SimpleNamespace(classify_utterance_domains=lambda raw:[],is_identity_query=lambda raw:False,identity_pole_vec=None,recent_pole_vectors=[])
  self.role_filler_binder.extract_slot_bindings=lambda raw:{}
  self._record_pole_telemetry_from_vectors=lambda p,r:None
  ro=self.dendritic_plateau_readout
  def cleanup(q,q_sdr2048,recent_poles):
   i=int(q.argmax());i=0 if bad=='same_row'and i==1 else i;v=ro.w_ca3_attractors[i];ro.last_top_pole_idx=i;return (v,[(.9,v)])if i<2 else (v,[])
  ro.clean_up_stimulus_in_ca3_attractor=cleanup
  if bad=='missing_label':
   def filter(ids):
    if self.current>=2:return list(ids)
    b=s['events'][self.current];from chronology_native_bridge import protected
    i=protected(b,list(ids))['fields']['label']['expected_sites'][0];return list(ids[:i])+list(ids[i+1:])
   self.clause_content_ids=filter
 def run(self):
  self.encode_text(self.s['raw']);p=self.compute_clause_attractor_poles(self.s['raw']);self._prepare_language_sequence(p[0],p,fast=True);return p,self._decoder_query(p[0],p)
def ledger(s):
 l=EventLedger();k=source_keys(s);l.rows={0:{k[0]},1:{k[1]}};return l
class Tests(unittest.TestCase):
 def run_mode(self,mode,s=SOURCE,bad=None,modify=None,cos=.96):
  c=ActualMethodFixture(s,bad,cos);l=ledger(s);logs=[]
  if modify:modify(l)
  with G13cScope(c,s,l,logs.append,mode).scope()as w:q,dec=c.run();selected=w.selected;prepared=w.prepared;decoded=w.decoded
  self.assertNotIn('compute_clause_attractor_poles',vars(c));return q,dec,selected,prepared,decoded,c.steps,logs
 def test_native_stock_vs_local_candidate_and_order_sham(self):
  a=self.run_mode('stock');b=self.run_mode('source_qualified');f=self.run_mode('fixed_threshold');r=self.run_mode('order_sham')
  self.assertEqual(len(a[0]),1);self.assertEqual(len(b[0]),2);self.assertEqual(len(f[0]),2);self.assertEqual(len(r[0]),2)
  self.assertTrue(b[3]and b[4]and r[3]and r[4]);self.assertEqual([x['row']for x in b[2]],[0,1]);self.assertTrue(torch.equal(b[5][0],b[0][0]));self.assertTrue(torch.equal(r[5][0],r[0][1]));self.assertTrue(torch.equal(b[1],r[1]));self.assertTrue(torch.equal(b[1],f[1]));self.assertTrue(any(x['stage']=='g13c_duplicate_decision'and not x['actual_duplicate']for x in b[-1]))
 def test_no_unknown_ambiguous_deranged_or_duplicate_authority(self):
  for mod in (lambda l:l.rows.pop(1),lambda l:l.rows[1].add('unknown'),lambda l:l.rows.__setitem__(2,set(l.rows[1]))):
   self.assertEqual(len(self.run_mode('source_qualified',modify=mod)[0]),1)
  self.assertEqual(len(self.run_mode('deranged_authority')[0]),1);self.assertEqual(len(self.run_mode('source_qualified',bad='same_row')[0]),1);self.assertEqual(len(self.run_mode('source_qualified',bad='missing_label')[0]),1)
 def test_fixed_control_not_authority(self):
  a=self.run_mode('fixed_threshold',modify=lambda l:l.rows.pop(1));self.assertEqual(len(a[0]),2);self.assertIsNone(a[2]);self.assertFalse(a[3]);self.assertFalse(a[4]);self.assertEqual(len(self.run_mode('fixed_threshold',cos=.99)[0]),1)
 def test_ordinary_native_distinct_unchanged(self):
  a=self.run_mode('stock',cos=.85);b=self.run_mode('source_qualified',cos=.85);self.assertEqual(len(a[0]),len(b[0]));self.assertTrue(torch.equal(a[1],b[1]));self.assertFalse(any(x['stage']=='g13c_duplicate_decision'for x in b[-1]))
 def test_source_clause_span_and_semantic_paraphrase_exact(self):
  rows=[r for r in PACKET['rows']if r['group']==SOURCE['group']and r['bits'][0]==SOURCE['bits'][0]and r['bits'][2]==SOURCE['bits'][2]];self.assertEqual(len(rows),2);self.assertEqual(source_keys(rows[0]),source_keys(rows[1]));q=copy.deepcopy(SOURCE);q['ordered_events'][1]=q['ordered_events'][0]
  with self.assertRaises(RuntimeError):source_keys(q)
 def test_same_event_unrecognized_source_no_hook(self):
  c=ActualMethodFixture(SOURCE);l=ledger(SOURCE);logs=[];q=copy.deepcopy(SOURCE);q['ordered_events'][1]=q['ordered_events'][0]
  with optional_dedup_scope(c,q,l,logs.append)as w:self.assertIsNone(w);self.assertNotIn('compute_clause_attractor_poles',vars(c))
  self.assertEqual(logs[0]['stage'],'g13c_no_scope')
if __name__=='__main__':unittest.main()
