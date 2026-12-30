import unittest,hashlib,struct,json
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from exact_witness_archive import frame,restore,MODES,MAGIC
class Exact(unittest.TestCase):
 def test_all_modes_and_signed_zero(self):
  x=np.random.default_rng(42).standard_normal((12,516)).astype(np.float32);x[1,2]=-0.;x[2,5]=0.;rows=[dict(id=str(i),feature_sha=data_sha256(torch.from_numpy(z.copy())))for i,z in enumerate(x)];source='1'*64
  for m in MODES:
   b,_,_=frame(x,rows,source,m);a,r=restore(b,b[-32:].hex(),source);self.assertEqual(a.tobytes(),x.tobytes());self.assertEqual(r,rows)
   with self.assertRaises(ValueError):restore(b,b[-32:].hex(),'2'*64)
   with self.assertRaises(ValueError):restore(b[:-1],b[-32:].hex(),source)

 def test_valid_pin_but_bad_canonical_body(self):
  x=np.ones((2,8),dtype=np.float32);rows=[dict(id=str(i),feature_sha=data_sha256(torch.from_numpy(z.copy())))for i,z in enumerate(x)];source='1'*64;b,_,_=frame(x,rows,source,'zlib');body=b[:-32];off=len(MAGIC)+4;n=struct.unpack('>I',body[len(MAGIC):off])[0]
  def pin(raw):return raw+hashlib.sha256(raw).digest()
  noncanonical=b' '+body[off:off+n];bad=pin(MAGIC+struct.pack('>I',len(noncanonical))+noncanonical+body[off+n:]);
  with self.assertRaises(ValueError):restore(bad,bad[-32:].hex(),source)
  bad=pin(body+b'junk')
  with self.assertRaises(ValueError):restore(bad,bad[-32:].hex(),source)
  bad=bytearray(b);bad[-33]^=1
  with self.assertRaises(ValueError):restore(bytes(bad),b[-32:].hex(),source)
  with self.assertRaises(ValueError):frame(x,[rows[0],rows[0]],source,'zlib')
