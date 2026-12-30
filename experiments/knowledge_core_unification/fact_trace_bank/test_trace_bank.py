import unittest
from dataclasses import replace
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS,_bank_digest
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from edge_index import Schema,Cue,EdgeIndex
from trace_bank import FactTraceBank,trace_digest

def obs(tag,ctx='north archive',wrapper='',revision=0,source=None):
 words=('Liam',ctx);raw=(wrapper+' | '.join(words)).encode();out=[];start=len(wrapper.encode())
 for i,(word,role,cls)in enumerate(zip(words,('giver','context'),('person','place'))):
  b=word.encode();pos=raw.index(b,start);start=pos+len(b)
  out.append(LiteralOccurrence('scene',source or tag,revision,f'{tag}-{i}',raw,pos,start,role,cls,word))
 return tuple(out)

class Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);self.r=Registry();self.scope=PilotScope(self.ro,self.r,capacity=8)
  self.schema=Schema('request_receiver',('giver','context'),0,('operation','context'),(0,1),'unknown');self.index=EdgeIndex(self.ro,self.scope,(self.schema,),cap=64)
  self.src={k:obs(k,ctx,wrap)for k,ctx,wrap in [('a','north archive',''),('para','north archive','Witness:'),('conflicting','north archive','Correction:'),('query','north archive','Query:'),('b','south archive','Other:'),('unknown','east archive','New:')]}
  for rs in self.src.values():
   for r in rs:self.r.add(r)
  self.q=torch.eye(64)[0];bank=capture_bank(self.ro);stage=self.scope.stage(self.ro,bank,(),self.src['a'][0],self.q.numpy().copy(),[1,7],[],1.)
  self.assertTrue(self.scope.validate_stage(self.ro,bank,(),stage));self.rows=stage.rows
  for k in FIELDS:setattr(self.ro,k,getattr(stage.bank,k).clone())
  self.sdr=ReadoutMath.compute_cortical_sdr2048([1,7],normalize=False);self.pin=_bank_digest(self.ro)
  self.c={k:self.index.declare(self.ro,Cue(self.schema,rs,('request_receiver',rs[1].identity),()))for k,rs in self.src.items()}
  self.bank=FactTraceBank(self.ro,self.index,cap=16,total_cells=64)
  for k in ('a','para','conflicting','b'):
   l,d=self.lease(k)
   with l:self.assertTrue(self.index.observe(self.ro,self.c[k],l,d,k,'positive'))
 def tearDown(self):
  self.assertEqual(_bank_digest(self.ro),self.pin);self.bank.close();self.index.close();self.scope.close()
 def lease(self,k):
  c=self.c[k];l=ReadLease(self.ro,self.scope,self.rows);d=l.cleanup(self.ro,c.anchor.raw.decode(),c.anchor,self.q,self.sdr);return l,d
 def write(self,k,event,payload):
  l,d=self.lease(k)
  with l,self.bank.capture(self.ro,self.c[k],l,d,k,event)as native_register:return native_register(d.receipt.row,payload)
 def read(self,k,prefix=(),pos=0,syntax=None):
  l,d=self.lease(k)
  with l,self.bank.read_scope(self.ro,l)as read:return read.apical_context(self.c[k],d,d.vector if syntax is None else syntax,prefix=prefix,pos=pos)
 def test_actual_native_global_conflict_fact_unique_and_prefix(self):
  # Arbitrary synthetic native registration call payloads, not source role
  # answer IDs; never included in address/annotation/index or lookup.
  self.assertEqual(self.write('a','event-a',[1,7,9]),'unique');self.assertEqual(self.write('b','event-b',[2,8,9]),'ambiguous')
  self.assertEqual(self.ro.episode_trace_status(0),'ambiguous');pin=trace_digest(self.ro)
  self.assertEqual(self.read('query')['trace'],[1,7,9]);self.assertEqual(self.read('b')['trace'],[2,8,9]);self.assertEqual(self.read('unknown')['trace_status'],'no_authority')
  self.assertEqual(self.read('query',[1],1)['trace_status'],'unique');self.assertEqual(self.read('query',[2],1)['trace_status'],'no_authority');self.assertEqual(self.read('query',[1,7,9],3)['trace_status'],'no_authority')
  self.assertEqual(self.read('query',syntax=torch.eye(64)[63])['trace_status'],'no_authority')
  l,d=self.lease('query')
  with l:self.assertEqual(l.apical_context(self.ro,d.vector,d.vector,d.receipt)['trace_status'],'ambiguous')
  self.assertEqual(trace_digest(self.ro),pin);self.assertEqual(self.bank.counts()['facts'],2)
 def test_exact_native_apical_cue_method_not_next_token(self):
  import ast,hashlib,types
  from pathlib import Path
  from typing import Dict,Optional
  self.write('a','a',[1,7,9]);self.write('b','b',[2,8,9])
  flat=Path(__file__).resolve().parents[1]/'source/main/ziwago/organism/flat.py'
  self.assertEqual(hashlib.sha256(flat.read_bytes()).hexdigest(),'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30')
  f=next(n for n in ast.walk(ast.parse(flat.read_text()))if isinstance(n,ast.FunctionDef)and n.name=='_language_apical_cue')
  env=dict(torch=torch,Dict=Dict,Optional=Optional);exec(compile(ast.Module(body=[f],type_ignores=[]),str(flat),'exec'),env)
  accessed=[];core=types.SimpleNamespace(dendritic_plateau_readout=self.ro,get_vec64=lambda t:(accessed.append(t)or torch.eye(64)[t]));native=env[f.name]
  # Onset same actual stable CA3 pole for both truly distinct captured facts;
  # no lookup of any next token. Continuation consumes actual prefix only.
  self.assertTrue(torch.equal(native(core,self.read('a'),0),native(core,self.read('b'),0)));self.assertEqual(accessed,[])
  self.assertTrue(torch.equal(native(core,self.read('a',[1],1),1),torch.eye(64)[1]));self.assertEqual(accessed,[1])
  self.assertIsNone(native(core,self.read('a',[2],1),1));self.assertEqual(accessed,[1])
 def test_same_fact_actual_payload_conflict_revocation(self):
  self.write('a','a',[1,7]);self.write('para','p',[1,7]);self.assertEqual(self.read('query')['trace_status'],'unique')
  self.write('conflicting','c',[2,8]);self.assertEqual(self.read('query')['trace_status'],'ambiguous');self.assertEqual(self.read('query')['trace'],[])
  self.r.revoke(self.src['conflicting'][1].occurrence_id);self.assertEqual(self.read('query')['trace'],[1,7]);self.assertEqual(self.ro.episode_trace_status(0),'ambiguous')
  self.r.revoke(self.src['para'][1].occurrence_id);self.assertEqual(self.read('query')['trace'],[1,7])
  self.r.revoke(self.src['a'][1].occurrence_id);self.assertEqual(self.read('query')['trace_status'],'no_authority')
 def test_one_shot_missing_duplicate_and_rollback(self):
  old=trace_digest(self.ro);refs=(self.ro.w_episode_trace,self.ro.w_episode_trace_len)
  for kind in ('missing','wrong_row','duplicate','exception','invalid'):
   l,d=self.lease('a')
   with l,self.assertRaises((ValueError,RuntimeError)):
    with self.bank.capture(self.ro,self.c['a'],l,d,'a',kind)as write:
     if kind=='wrong_row':write(1,[1])
     elif kind=='duplicate':write(0,[1]);write(0,[2])
     elif kind=='exception':write(0,[1]);raise RuntimeError('injected after native write')
     elif kind=='invalid':write(0,[-1])
   self.assertEqual(trace_digest(self.ro),old);self.assertIs(self.ro.w_episode_trace,refs[0]);self.assertIs(self.ro.w_episode_trace_len,refs[1]);self.assertEqual(self.bank.counts()['events'],0)
  self.assertEqual(self.write('a','success',[1]),'unique')
  with self.assertRaises(ValueError):self.write('a','success',[2])
  self.assertEqual(self.read('a')['trace'],[1])
 def test_current_positive_annotation_and_no_trace_reconstruction(self):
  # A genuine stock row trace exists, but it was not captured from an actual
  # fact event by this bank. It cannot authorize unknown/no acquired fact.
  self.ro.register_episode_trace(0,[3,4]);self.assertEqual(self.read('a')['trace_status'],'missing');self.assertEqual(self.read('unknown')['trace_status'],'no_authority')
  l,d=self.lease('query')
  with l,self.assertRaises(ValueError):
   with self.bank.capture(self.ro,self.c['query'],l,d,'a','wrong-source'):pass
  self.assertEqual(self.bank.counts()['events'],0)
 def test_read_scope_stale_global_source_and_fact_epoch(self):
  self.write('a','a',[1,7]);l,d=self.lease('a')
  with l,self.bank.read_scope(self.ro,l)as r:
   self.assertEqual(r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)['trace_status'],'unique')
   self.write('b','b',[2,8])
   with self.assertRaises(ValueError):r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)
  l,d=self.lease('a')
  with l,self.bank.read_scope(self.ro,l)as r:
   self.r.revoke(self.src['para'][1].occurrence_id)
   with self.assertRaises(ValueError):r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)
  l,d=self.lease('a')
  with l,self.bank.read_scope(self.ro,l)as r:
   self.ro.w_episode_trace[0,0]=1
   with self.assertRaises(ValueError):r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)
 def test_fact_annotation_conflict_refuses_and_cross_query_scope(self):
  self.write('a','a',[1,7]);l,d=self.lease('a')
  with l,self.bank.read_scope(self.ro,l)as r:
   self.assertEqual(r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)['trace_status'],'unique')
   with self.assertRaises(ValueError):r.apical_context(self.c['query'],d,d.vector,prefix=(),pos=0)
  old=trace_digest(self.ro);l,d=self.lease('a')
  with l:self.assertTrue(self.index.observe(self.ro,self.c['a'],l,d,'explicit-negative','negative'))
  self.assertEqual(self.read('query')['trace_status'],'no_authority')
  with self.assertRaises(ValueError):self.write('a','conflict',[2])
  self.assertEqual(trace_digest(self.ro),old);self.assertEqual(self.bank.counts()['events'],1)
 def test_bounds_and_empty_native_payload(self):
  tiny=FactTraceBank(self.ro,self.index,cap=1,total_cells=1);before=trace_digest(self.ro);l,d=self.lease('a')
  with l,self.assertRaises(ValueError):
   with tiny.capture(self.ro,self.c['a'],l,d,'a','too-many')as w:w(0,[1,7])
  self.assertEqual(trace_digest(self.ro),before);self.assertEqual(tiny.counts()['events'],0)
  l,d=self.lease('a')
  with l,tiny.capture(self.ro,self.c['a'],l,d,'a','empty')as w:self.assertEqual(w(0,[]),'missing')
  l,d=self.lease('a')
  with l,tiny.read_scope(self.ro,l)as r:self.assertEqual(r.apical_context(self.c['a'],d,d.vector,prefix=(),pos=0)['trace_status'],'missing')
  l,d=self.lease('a')
  with l,self.assertRaises(ValueError):
   with tiny.capture(self.ro,self.c['a'],l,d,'a','cap'):pass
  tiny.close()
 def test_quarantine_if_external_source_changes_mid_observation(self):
  before=trace_digest(self.ro);l,d=self.lease('a')
  with l,self.assertRaises(ValueError):
   with self.bank.capture(self.ro,self.c['a'],l,d,'a','stale')as w:
    w(0,[1]);self.r.revoke(self.src['para'][1].occurrence_id)
  self.assertEqual(trace_digest(self.ro),before);self.assertEqual(self.bank.counts()['events'],0);self.assertTrue(self.bank.quarantined)
if __name__=='__main__':unittest.main()
