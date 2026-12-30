"""Actual pinned native prep and get_vec64 methods on isolated fixture only."""
import json,unittest,types
from pathlib import Path
import torch
from query_marker_motor import *
from source_qualified_dedup_v2 import G13cV2Scope
from event_only_admission import EventLedger
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

PACK=Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json')
class Sensor:
 def project_token_to_cortex(self,id):
  g=torch.Generator().manual_seed(id);return torch.randn(64,generator=g)
class Mini:
 get_vec64=Flat.get_vec64
 def __init__(self,srcs):
  self.learning_enabled=False;self._evaluation_depth=1;self.srcs={s['raw']:s['bpe']['ids']for s in srcs};self.vsa_encoder=Sensor();self._vec64_cache={};self.seen=[];self.native_plan=[];self.moe_cortex=types.SimpleNamespace(capture_query_integration=False)
  def prior_chronology_prep(q,pp,*a,**kw):return Flat._prepare_language_sequence(self,q,pp,*a,**kw)
  self._prepare_language_sequence=prior_chronology_prep
 def encode_text(self,raw):return list(self.srcs[raw])
 def _require_life(self):return types.SimpleNamespace(hippo=None)
 def _cortical_step(self,x,**kw):
  self.seen.append(x.clone());return types.SimpleNamespace(active_expert_names=['fixture'])
 _single_tick_cortical_step=_cortical_step

def paired():
 rows=json.loads(PACK.read_text())['rows']; first=rows[0]; last=next(s for s in rows if s['group']==first['group'] and s['ordered_events']==first['ordered_events'] and s['query']['marker']['literal']!=first['query']['marker']['literal'] and all(a['span']['literal']==b['span']['literal'] for a,b in zip(s['events'],first['events'])))
 return first,last

def route(core,source,pp):
 # This fixture constructs only the actual source-scope contract fields. Real
 # live G13cV2 selection/cleanup/row binding must be qualified by native owner.
 c=object.__new__(G13cV2Scope);c.core=core;c.source=source;c.g13c_mode='source_qualified';c.canonical_ok=True;c.full_bpe_ok=True;c.selected=tuple(dict(ordinal=i,row=i,protected={'overall':True})for i,p in enumerate(pp));c.ledger=EventLedger();c.ledger.rows={0:{source_keys(source)[0]},1:{source_keys(source)[1]}};c.g13c_ledger_sha=c.ledger.sha()
 c.auth=lambda v: next((c.selected[i] for i,p in enumerate(pp) if v is p),None);return c

class TestMotor(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.srcs=paired();self.core=Mini(self.srcs);self.book=MarkerCodebook.from_sources(self.core,self.srcs)
  g=torch.Generator().manual_seed(941);self.pp=[torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0) for i in range(2)]
 def pilot(self,source,mode):
  log=[];self.core.seen=[];c=route(self.core,source,self.pp)
  with QueryMarkerMotorScope(self.core,source,c,self.book,mode,log.append,read_only=True).scope()as m:self.core._prepare_language_sequence(self.pp[0],self.pp,fast=False,concepts=['immutable fixture'])
  assert m.qualified and len(self.core.seen)==3;return self.core.seen,log
 def test_native_method_actual_steps_and_controls(self):
  a,b=self.srcs; outputs={}
  for mode in MODES:
   x,rx=self.pilot(a,mode);y,ry=self.pilot(b,mode);self.assertEqual(len(rx),4);self.assertEqual(len(ry),4)
   self.assertTrue(torch.equal(x[0],self.pp[0])and torch.equal(x[1],self.pp[1])and torch.equal(y[0],x[0])and torch.equal(y[1],x[1]));self.assertEqual(rx[-1]['concepts'],['immutable fixture']); self.assertFalse(rx[-1]['decoder_sum_modified'])
   if mode in ('stock','common','orthogonal'):self.assertTrue(torch.equal(x[2],y[2]))
   else:self.assertFalse(torch.equal(x[2],y[2]))
   if mode!='stock':self.assertAlmostEqual(rx[-1]['geometry']['angle'],ANGLE,places=6);self.assertAlmostEqual(ry[-1]['geometry']['angle'],ANGLE,places=6)
   outputs[mode]=x[2]
  self.assertTrue(torch.equal(outputs['stock'],torch.nn.functional.normalize(self.pp[-1].roll(1),dim=-1)))
  self.assertFalse(torch.equal(outputs['marker'],outputs['common']))
 def test_no_foreign_authority_and_no_training(self):
  c=route(self.core,self.srcs[0],self.pp);c.ledger.rows[0]={'foreign'};log=[];self.core.seen=[]
  with QueryMarkerMotorScope(self.core,self.srcs[0],c,self.book,'marker',log.append,read_only=True).scope()as m:self.core._prepare_language_sequence(self.pp[0],self.pp)
  self.assertFalse(m.qualified);self.assertEqual(log[-1]['stage'],'G13F_marker_refused');self.assertTrue(torch.equal(self.core.seen[2],torch.nn.functional.normalize(self.pp[-1].roll(1),dim=-1)))
  with self.assertRaises((ValueError,RuntimeError)):QueryMarkerMotorScope(self.core,self.srcs[0],c,self.book,'marker',log.append)
  self.core._evaluation_depth=0
  with self.assertRaises((ValueError,RuntimeError)):QueryMarkerMotorScope(self.core,self.srcs[0],c,self.book,'marker',log.append,read_only=True)
 def test_literal_tamper_and_code_mutation(self):
  import copy
  bad=copy.deepcopy(self.srcs[0]);bad['query']['marker']['ids'][0]+=1
  with self.assertRaises((ValueError,RuntimeError)):marker_ids(bad)
  self.book.entries[0][2][0]+=1
  with self.assertRaises((ValueError,RuntimeError)):self.book.vector(self.core,self.book.entries[0][0])
 def test_actual_native_G13c_scope_composition(self):
  from test_source_qualified_dedup import ActualMethodFixture,ledger
  a,b=self.srcs
  class Integrated(ActualMethodFixture):
   get_vec64=Flat.get_vec64
   def __init__(self,s,other):
    super().__init__(s);self.learning_enabled=False;self._evaluation_depth=1;self.other=other;self._vec64_cache={};self.vsa_encoder=Sensor()
   def encode_text(self,raw):
    return self.other['bpe']['ids'] if raw==self.other['raw'] else super().encode_text(raw)
  runs={}
  for mode in MODES:
   core=Integrated(a,b);book=MarkerCodebook.from_sources(core,(a,b));logs=[];l=ledger(a)
   with G13cV2Scope(core,a,l,logs.append,'source_qualified').scope()as c:
    with QueryMarkerMotorScope(core,a,c,book,mode,logs.append,read_only=True).scope()as m:p,dec=core.run()
    self.assertTrue(c.prepared and c.decoded and m.qualified);self.assertEqual([x['row'] for x in c.selected],[0,1])
   self.assertEqual(len(core.steps),3);self.assertTrue(torch.equal(core.steps[0],p[0]));self.assertTrue(torch.equal(core.steps[1],p[1]));self.assertEqual(digest(core.steps[2]),next(r['geometry']['actual_sha']for r in logs if r['stage']=='G13F_motor_receipt'))
   planned=[r for r in logs if r['stage']=='chronology_actual_prep_step'];self.assertEqual(len(planned),3);self.assertNotEqual(digest(core.steps[2]),digest(torch.nn.functional.normalize(p[-1].roll(1),dim=-1))) if mode!='stock' else self.assertEqual(digest(core.steps[2]),digest(torch.nn.functional.normalize(p[-1].roll(1),dim=-1)))
   self.assertNotIn('_prepare_language_sequence',vars(core));runs[mode]=(dec,core.steps)
  for mode in MODES:self.assertTrue(torch.equal(runs[mode][0],runs['stock'][0]))
 def test_degenerate_no_amplification(self):
  m=torch.ones(64);self.assertTrue(torch.equal(motor_transport(m,None,'stock')[0],m))
  with self.assertRaises((RuntimeError,ValueError)):motor_transport(m,m,'marker')
  out,r=motor_transport(m,torch.arange(64,dtype=torch.float32),'marker');self.assertAlmostEqual(float(out.double().norm()),8.,places=6);self.assertAlmostEqual(r['angle'],ANGLE,places=6)
if __name__=='__main__':unittest.main()
