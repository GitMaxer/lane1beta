import unittest,hashlib
from dataclasses import replace
import numpy as np
from packed_bank import Binding,pack,PackedBank
from quantize import encode
class TestPacked(unittest.TestCase):
 def setUp(self):
  self.b=Binding(1,"train-1","1"*64,"2"*64);self.x=np.linspace(-.9,.8,516,dtype=np.float32);self.owner=object();self.epoch=(1,2,3,4)
 def test_codec_exact(self):
  for mode in ("fp32","fp16","int8","int4"):
   e=pack(self.b,self.x,mode);v,m=encode(self.x,mode)
   np.testing.assert_array_equal(e.decode(),v);self.assertEqual(e.error_bound,m["error_bound"]);self.assertEqual(e.body_bytes(),m["payload_bytes"]);self.assertEqual(hashlib.sha256(e.payload).hexdigest(),m["encoded_sha256"])
 def test_stale_and_foreign(self):
  e=pack(self.b,self.x,"int4");bank=PackedBank(self.owner,"3"*64,self.epoch,[e])
  self.assertIsNotNone(bank.lookup(self.owner,"3"*64,self.epoch,self.b))
  for owner,w,ep,b in [(object(),"3"*64,self.epoch,self.b),(self.owner,"4"*64,self.epoch,self.b),(self.owner,"3"*64,(2,2,3,4),self.b),(self.owner,"3"*64,self.epoch,replace(self.b,row=2)),(self.owner,"3"*64,self.epoch,replace(self.b,fact_digest="4"*64))]:
   self.assertIsNone(bank.lookup(owner,w,ep,b))
  bank.close();self.assertIsNone(bank.lookup(self.owner,"3"*64,self.epoch,self.b))
 def test_integrity_budget(self):
  e=pack(self.b,self.x,"int4")
  for x in (replace(e,payload=b"\xff"+e.payload[1:]),replace(e,scale=e.scale*2),replace(e,error_bound=0.),replace(e,binding=replace(self.b,source_digest="4"*64))):
   with self.assertRaises(ValueError):x.decode()
  with self.assertRaises(ValueError):PackedBank(self.owner,"3"*64,self.epoch,[e,e])
  with self.assertRaises(ValueError):PackedBank(self.owner,"3"*64,self.epoch,[e],max_bytes=100)
if __name__=="__main__":unittest.main()
