"""Small gate/position controls (no mock result claimed as a native run)."""
import hashlib,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import sleep_inverse as m

class TestGate(unittest.TestCase):
 def test_missing_pairs_refuse(self):
  self.assertEqual(m.calibrate({}, {}, None, lambda x:None),{})
  self.assertEqual(m.calibrate({"train-0-one":{}},{"train-0-one":{}},None,lambda x:None),{})
 def test_scope_and_controls(self):
  base=torch.ones(516);d=torch.full((516,),.01);wrong=torch.full((516,),.02)
  loop=NS(w_projector=torch.zeros(1),last_spike_nonzero=True,decoder_input=lambda x:x)
  ctrl=NS(event=NS(source_id="held"),lease=object(),selected=NS(authority=True,receipt=NS(row=1)),fact_permit=object())
  def component(q,prefix,pos,*a,**kw):return loop.decoder_input(q)
  core=NS(spiking_language_loop=loop,chemistry=NS(tick=1200),_language_token_components=component)
  writer=NS(_digest_rows=lambda:"side",row_current=lambda r:r==1,leaf_current=lambda s:True,leaves={"train":(NS(key="one"),),"held":(NS(key="one"),)},current_fact=lambda s,p:True)
  nr=NS(digest=lambda *a:"owner",data_sha256=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest())
  bank={1:dict(source="train",row=1,alpha=.5,delta=d,wrong=wrong)}
  fake=dict(actual={"learned_eos":True,"physical_ticks":1},ranks=[{"eventful":True,"winner":3,"target":3}],exact=True,events=[],receipts=[],scoped=[],owner_after="owner",sidecar_after="side")
  observed={};logs=[]
  def panel(*a,**kw):
   mode=a[8];ctrl.lease=object();ctrl.selected.authority=True;loop.last_spike_nonzero=True
   actual=core._language_token_components(base,[],0)
   stop=core._language_token_components(base,[3],1)
   loop.last_spike_nonzero=False
   silent=core._language_token_components(base,[],0)
   loop.last_spike_nonzero=True;ctrl.selected.authority=False
   unknown=core._language_token_components(base,[],0)
   ctrl.selected.authority=True;writer.current_fact=lambda *a:False
   stale=core._language_token_components(base,[],0)
   writer.current_fact=lambda *a:True;ctrl.lease=None
   observed[mode]=(actual,stop,silent,unknown,stale)
   return {"held":fake}
  with patch.object(m.orig,"panel",panel):
   m.compare(core,writer,ctrl,nr,[],[],None,None,None,None,logs.append,lambda:None,{"held":fake},bank)
  for mode,v in observed.items():
   want={"source_calibrated":base+d,"opposite":base-d,"wrong_source":base+wrong,"stock_repeat":base}[mode]
   self.assertTrue(torch.equal(v[0],want))
   self.assertTrue(all(torch.equal(x,base)for x in v[1:]))
  self.assertEqual(len([v for v in logs if v["stage"]=="inverse_actual_read"]),3)

if __name__=="__main__":unittest.main()
