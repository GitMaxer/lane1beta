import json,unittest,types
from pathlib import Path
import torch
from chronology_typed_filter import registry,choose_clean,EventClauseFilterScope,MODES
from event_only_admission import inventory
from test_source_qualified_dedup import ActualMethodFixture,ledger,SOURCE,PACKET,Flat
from source_qualified_dedup_v2 import G13cV2Scope
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
ENC={v:k for k,v in _GPT2_BYTE_DECODER.items()}
def token_raw(ws):
 out={}
 for w in ws:
  for t,p in zip(w.ids,w.pieces):
   z=''.join(ENC[b]for b in p)
   if t in out:assert z==out[t]
   out[t]=z
 return out
class SingleFixture:
 """Pinned native clause loop, filter, SDR address; simulated cleanup and q, no owner."""
 compute_clause_attractor_poles=Flat.compute_clause_attractor_poles;clause_content_ids=Flat.clause_content_ids;ca3_sdr_address=Flat.ca3_sdr_address;CONTENT_STOP=Flat.CONTENT_STOP
 def __init__(self,parent,event):
  self.full,ws=registry(parent,event);self._id_to_token_raw=token_raw(ws.values());self.vecs=[];self.sdrs=[];self.role_filler_binder=types.SimpleNamespace(extract_slot_bindings=lambda raw:{},rewrite_utterance_to_canonical_for_ca3=lambda raw,*a:raw);self.dialogue_state=types.SimpleNamespace(classify_utterance_domains=lambda raw:[],is_identity_query=lambda raw:False,identity_pole_vec=None,recent_pole_vectors=[]);self._record_pole_telemetry_from_vectors=lambda p,r:None;self.dendritic_plateau_readout=types.SimpleNamespace(_compute_cortical_sdr2048=self.sdr,clean_up_stimulus_in_ca3_attractor=lambda v,**kw:(v,[]))
 def encode_text(self,raw):assert raw==self.full.raw;return list(self.full.ids)
 def decode_token(self,t):return bytes(_GPT2_BYTE_DECODER[c]for c in self._id_to_token_raw[t]).decode()
 def compute_stimulus_vec64(self,ids):self.vecs.append(list(ids));return torch.eye(64)[len(ids)%64].clone()
 def sdr(self,ids,normalize=False):self.sdrs.append(list(ids));return torch.eye(2048)[len(ids)%2048].clone()
 def _prepare_language_query(self,raw,q):return self.compute_clause_attractor_poles(raw)
class MultiFixture(ActualMethodFixture):
 clause_content_ids=Flat.clause_content_ids;ca3_sdr_address=Flat.ca3_sdr_address
 def __init__(self,s):
  super().__init__(s);_,ws=registry(s);self._id_to_token_raw=token_raw(ws.values());self._id_to_token_raw.update(token_raw([registry(s)[0]]));q=s['query']['standalone_expected_bpe'];import base64
  for t,p in zip(q['ids'],q['pieces_b64']):self._id_to_token_raw[t]=''.join(ENC[b]for b in base64.b64decode(p))
 def decode_token(self,t):return bytes(_GPT2_BYTE_DECODER[c]for c in self._id_to_token_raw[t]).decode()
 def _prepare_language_query(self,raw,q):
  p=self.compute_clause_attractor_poles(raw);self._prepare_language_sequence(p[0],p,fast=True);return p,self._decoder_query(p[0],p)
class Tests(unittest.TestCase):
 def test_clean_per_facet_source_budget_all12(self):
  ps={r['source_id']:r for r in PACKET['rows']}
  for event in inventory(PACKET):
   c=SingleFixture(ps[event['parent_source']],event);w=c.full;native=c.clause_content_ids(w.ids);scope=EventClauseFilterScope(c,ps[event['parent_source']],'common_base',lambda _:None,event=event);stock=scope.fallback_base(w);self.assertEqual(len(native),17);self.assertEqual(len(stock),15);self.assertEqual(choose_clean(w,native,'ref')[1]['status'],'unmatched_clean_budget')
   for facet,n in [('ref',4),('mass',2)]:
    p,pr=choose_clean(w,stock,facet);s,sr=choose_clean(w,stock,facet+'_sham');self.assertEqual(len(p),len(s));self.assertEqual(len(p),15+n);self.assertEqual(pr['status'],'clean_pair_qualified');self.assertEqual(sr['status'],'clean_pair_qualified');self.assertFalse(set(sr['added_sites'])&(set(w.ref)|set(w.mass)))
   z,r=choose_clean(w,stock,'full_descriptive');self.assertEqual(len(z),21);self.assertEqual(r['status'],'descriptive_no_clean_same_dose_claim');self.assertEqual(len(r['clean_pool']),5)
 def test_actual_native_clause_and_fallback_ids_delivered(self):
  event=inventory(PACKET)[0];parent=next(r for r in PACKET['rows']if r['source_id']==event['parent_source'])
  for mode in MODES:
   c=SingleFixture(parent,event);logs=[];sc=EventClauseFilterScope(c,parent,mode,logs.append,event=event);primary=c.clause_content_ids(c.full.ids);base=sc.fallback_base(c.full);want_primary,_=choose_clean(c.full,primary if mode=='stock'else base,mode);want_fallback,_=choose_clean(c.full,base,mode)
   with EventClauseFilterScope(c,parent,mode,logs.append,event=event).scope():ids=c.encode_text(event['raw']);q=c.compute_stimulus_vec64(ids);c._prepare_language_query(event['raw'],q)
   self.assertEqual(c.vecs[-2:],[want_primary,want_fallback]);self.assertEqual(c.sdrs[-2:],[want_primary,want_fallback]);self.assertTrue(any(x['stage']=='g13d_filter'and x['point']=='primary_clause'for x in logs));self.assertTrue(any(x['stage']=='g13d_filter'and x['point']=='fallback_stimulus'for x in logs));self.assertNotIn('clause_content_ids',vars(c))
 def test_native_g13c_live_scope_composition_fixture(self):
  for mode in MODES:
   c=MultiFixture(SOURCE);l=ledger(SOURCE);fl=[];cl=[]
   with EventClauseFilterScope(c,SOURCE,mode,fl.append).scope(),G13cV2Scope(c,SOURCE,l,cl.append,'source_qualified').scope()as w:
    ids=c.encode_text(SOURCE['raw']);p,q=c._prepare_language_query(SOURCE['raw'],torch.eye(64)[0]);self.assertEqual(len(p),2);self.assertTrue(w.prepared);self.assertEqual([x['row']for x in w.selected],[0,1]);fields=[x['protected']['fields']for x in w.selected];
    for f in fields:
     self.assertTrue(f['label']['complete']);self.assertEqual(all(f[k]['complete']for k in ('sender.ref','recipient.ref')),mode in ('ref','full_descriptive'));self.assertEqual(all(f[k]['complete']for k in ('sender.mass','recipient.mass')),mode in ('mass','full_descriptive'))
   self.assertTrue(any(x['stage']=='g13d_actual_stimulus'for x in fl));self.assertNotIn('compute_clause_attractor_poles',vars(c))
 def test_ambiguous_stock_occurrence_refuse(self):
  event=inventory(PACKET)[0];parent=next(r for r in PACKET['rows']if r['source_id']==event['parent_source']);c=SingleFixture(parent,event);stock=c.clause_content_ids(c.full.ids);duplicate=next(t for t in stock if stock.count(t)>1);stock.remove(duplicate)
  with self.assertRaises(RuntimeError):choose_clean(c.full,stock,'ref')
if __name__=='__main__':unittest.main()
