import torch,unittest,struct
from dataclasses import replace
from native_credit_ledger import digest
from sparse_credit_ledger import full_digest
from indexed_phase_archive import empty,encode,open_index,seek,verify_all,HEAD
class Indexed(unittest.TestCase):
 def test_seek_checkpoints_parent_and_corruption(self):
    base=torch.zeros(256,50257);c0,v0=empty();init=full_digest(base,c0,v0);c=torch.tensor([5,50256]);sn=[]
    for i in range(5):
      v=torch.ones(516,2)*(i+1);v[0,-1]=-0.;sn.append((c,v))
    pins=tuple(full_digest(base,a,b)for a,b in sn)
    for stride in(1,3,5):
      raw,_=encode(base,sn,'a'*64,'b'*64,init,pins,stride);q=open_index(raw,digest(raw),'a'*64,'b'*64,init,pins);allz=verify_all(base,q)
      with self.assertRaises((ValueError,RuntimeError)):seek(base,replace(q),0)
      for i,(c,v)in enumerate(sn):
        cc,vv,n=seek(base,q,i);self.assertEqual(n,i%stride+1);self.assertTrue(torch.equal(c,cc));self.assertTrue(torch.equal(v.view(torch.int32),vv.view(torch.int32)));self.assertTrue(torch.equal(allz[i][1].view(torch.int32),vv.view(torch.int32)))
      bad=bytearray(raw);struct.pack_into('<h',bad,HEAD.size,0)
      for z in(bytes(bad),raw[:-1],raw+b'X'):
        with self.assertRaises((ValueError,RuntimeError)):open_index(z,digest(z),'a'*64,'b'*64,init,pins)
