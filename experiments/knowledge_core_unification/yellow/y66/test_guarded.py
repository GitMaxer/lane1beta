import unittest,threading
from types import SimpleNamespace
import torch
from guarded_gain import GuardedPopulationGain
class Box:
 def __init__(self,**kw):self.__dict__.update(kw)
class Lease:
 def __init__(self,ro):self.ro=ro;self.active=True
 def _check(self,ro):
  if not self.active or ro is not self.ro:raise ValueError("stale")
class Fixture:
 def __init__(self,training=False):
  self.x=torch.arange(516,dtype=torch.float32);self.y=self.x+1;self.events=[]
  self.loop=Box(architecture_id="base",ARCHITECTURE="base",d_features=516,decoder_axis=None,last_spike_nonzero=True,cortical_features=lambda o:self.x,decoder_input=lambda x:x)
  self.core=Box(spiking_language_loop=self.loop);self.ro=Box()
  self.cue=Box();self.ctx=Box();self.leaf=Box();self.context=Box()
  self.ev=Box(source_id="s",split="train"if training else"held_wrapper")
  self.vector=object();self.prop=object();self.scope=Box(_selected=[(self.vector,self.prop)],resolve_selected=lambda c,x:self.prop if c is self.core and x is self.vector else None)
  self.selected=Box(authority=True,receipt=Box(row=0));self.permit=Box(slot=("s",),status="QUALIFIED",evidence_digest="proof",fact_epoch=1,fact_source_epoch=1,query_source_epoch=1)
  self.ok=True;self.source_ok=True;self.row_ok=True
  self.q=Box(core=self.core,ro=self.ro,event=self.ev,source_scope=self.scope,lease=Lease(self.ro),selected=None if training else self.selected,fact_permit=None if training else self.permit,prompt_ids=[1,2])
  self.w=Box(ro=self.ro,writer_active=training,leaf_current=lambda s:self.source_ok and s=="s",row_current=lambda r:self.row_ok and r==0,current_event=self.ev,actual_sources=[("s",self.leaf,self.context,(1,2),(1,))],receipts={"s":(self.cue,self.ctx)},leaves={"s":(self.leaf,self.context)},rows=[Box(receipt=self.leaf)],registry=Box(epoch=1),leaf_registry=Box(epoch=1),fact_registry=Box(epoch=1,release=lambda p:None),current_fact=lambda s,p:self.ok and p is self.permit,qualify_fact=lambda s:("QUALIFIED",self.permit)if self.ok else("UNKNOWN",None))
  self.g=GuardedPopulationGain(self.w,self.q,self.q,self.loop,0.,self.events.append);self.out=Box(language_onset=True)
class T(unittest.TestCase):
 def test_read_and_stale(self):
  f=Fixture();self.assertIs(f.g.features(f.out),f.x);v=f.g.decoder(f.x);self.assertEqual(int(v[384:512].count_nonzero()),0);self.assertTrue(torch.equal(v[:384],f.x[:384]))
  f.ok=False
  with self.assertRaises(RuntimeError):f.g.decoder(f.x)
  self.assertTrue(torch.equal(f.x,torch.arange(516,dtype=torch.float32)))
 def test_before_decoder_revocation(self):
  for change in ("source_ok","row_ok","lease","epoch"):
   f=Fixture();f.g.features(f.out)
   if change=="lease":f.q.lease.active=False
   elif change=="epoch":f.w.registry.epoch+=1
   else:setattr(f,change,False)
   with self.assertRaises(RuntimeError):f.g.decoder(f.x)
 def test_qualified_rowless_writer_and_credit(self):
  f=Fixture(True);f.g.features(f.out);self.assertEqual(int(f.g.decoder(f.x)[384:512].count_nonzero()),0);self.assertEqual(int(f.g.decoder(f.x)[384:512].count_nonzero()),0)
  self.assertEqual(int(f.g.decoder(f.y)[384:512].count_nonzero()),0)
  self.assertTrue(any(r.get("route")=="actual_writer_occurrence"and r.get("row")is None for r in f.events))
  f.w.actual_sources=[]
  with self.assertRaises(RuntimeError):f.g.decoder(f.y)
 def test_writer_without_valid_occurrence(self):
  f=Fixture(True);f.w.actual_sources=[];f.g.features(f.out);self.assertIs(f.g.decoder(f.x),f.x)
 def test_same_hop_no_credit_without_forward(self):
  f=Fixture(True);f.g.features(f.out)
  with self.assertRaises(RuntimeError):f.g.decoder(f.y)
 def test_nononset_exact_and_no_upgrade(self):
  f=Fixture();f.out.language_onset=False;f.g.features(f.out);self.assertIs(f.g.decoder(f.x),f.x)
  f=Fixture();f.ok=False;f.g.features(f.out);f.ok=True;self.assertIs(f.g.decoder(f.x),f.x)
 def test_close_and_foreign(self):
  f=Fixture();f.g.features(f.out);errors=[]
  def run():
   try:f.g.decoder(f.x)
   except RuntimeError as e:errors.append(str(e))
  t=threading.Thread(target=run);t.start();t.join();self.assertEqual(len(errors),1);self.assertEqual(int(f.g.decoder(f.x)[384:512].count_nonzero()),0)
  f.g.close()
  with self.assertRaises(RuntimeError):f.g.decoder(f.x)
if __name__=="__main__":unittest.main()
