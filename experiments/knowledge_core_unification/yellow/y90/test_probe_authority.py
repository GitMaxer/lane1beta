import unittest,types,threading
import numpy as np
from probe_authority import ProbeAuthorityBank,digest
class Registry:
 def __init__(self):self.epoch=1
class Fact(Registry):
 def __init__(self):super().__init__();self.sources=Registry();self.live=True;self.releases=0
 def release(self,p):self.releases+=1
class Writer:
 def __init__(self):
  self.registry=Registry();self.leaf_registry=Registry();self.fact_registry=Fact();self.ro=types.SimpleNamespace(episode_trace_status=lambda row:"unique")
  self.sid="train-a";self.receipts={self.sid:(object(),object())};self.leaves={self.sid:(object(),object())};self.rows=[types.SimpleNamespace(receipt=types.SimpleNamespace(source_id=self.sid))];self.writer_active=True;self.current_event=types.SimpleNamespace(source_id=self.sid);self.revoked=False
 def leaf_current(self,s):return s==self.sid and not self.revoked
 def row_current(self,r):return r==0 and not self.revoked
 def qualified_rows(self,s):return [0] if self.leaf_current(s)else None
 def qualify_fact(self,s):return ("QUALIFIED",types.SimpleNamespace(slot=1,status="QUALIFIED",evidence_digest="proof",fact_epoch=1,fact_source_epoch=1,query_source_epoch=1))if self.fact_registry.live else ("REVOKED",None)
 def current_fact(self,s,p):return self.fact_registry.live
class T(unittest.TestCase):
 def setUp(self):
  self.w=Writer();x=np.ones(516,np.float64);self.p={"train-a":dict(x=x,target=3,row=0,feature_sha=digest(x),kind="actual_current_training_probe")}
 def test_current(self):
  b=ProbeAuthorityBank(self.w,self.p);r=b.check("train-a",3);self.assertEqual(len(r),1);self.assertGreater(self.w.fact_registry.releases,0);b.close()
  with self.assertRaises(RuntimeError):b.check()
 def test_revoked_fact(self):
  b=ProbeAuthorityBank(self.w,self.p);self.w.fact_registry.live=False
  with self.assertRaises(RuntimeError):b.check()
 def test_row_identity(self):
  b=ProbeAuthorityBank(self.w,self.p);self.w.rows[0].receipt=types.SimpleNamespace(source_id="train-a")
  with self.assertRaises(RuntimeError):b.check()
 def test_epoch(self):
  b=ProbeAuthorityBank(self.w,self.p);self.w.fact_registry.sources.epoch+=1
  with self.assertRaises(RuntimeError):b.check()
 def test_foreign_target(self):
  b=ProbeAuthorityBank(self.w,self.p)
  with self.assertRaises(RuntimeError):b.check("train-a",4)
 def test_immutable_copy(self):
  b=ProbeAuthorityBank(self.w,self.p);self.p["train-a"]["x"][0]=9;self.assertTrue(b.probes["train-a"]["x"][0]==1);self.assertEqual(len(b.check()),1)
 def test_foreign_thread(self):
  b=ProbeAuthorityBank(self.w,self.p);a=[]
  def f():
   try:b.check()
   except RuntimeError:a.append(True)
  t=threading.Thread(target=f);t.start();t.join();self.assertEqual(a,[True])
if __name__=="__main__":unittest.main()
