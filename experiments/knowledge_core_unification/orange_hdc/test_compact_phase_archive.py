import unittest,torch
from native_credit_ledger import digest
from sparse_credit_ledger import full_digest
from compact_phase_archive import empty,encode,decode
class CompactArchive(unittest.TestCase):
 def test_signed_zero_rollback_chain(self):
    base=torch.zeros(256,50257);c0,v0=empty();init=full_digest(base,c0,v0);c=torch.tensor([0,50256]);v=torch.ones(516,2);v[0,-1]=-0.;u=v.clone();u[0,0]=2;d=torch.tensor([50256]);w=u[:,1:].contiguous()
    snaps=[(c,v),(c,u),(d,w)];pins=tuple(full_digest(base,a,b)for a,b in snaps)
    for inc in(False,True):
      raw,_=encode(base,snaps,'a'*64,'b'*64,init,pins,inc);z=decode(base,raw,digest(raw),'a'*64,'b'*64,init,pins)
      for (a,b),(cc,vv)in zip(snaps,z):self.assertTrue(torch.equal(a,cc));self.assertTrue(torch.equal(b.view(torch.int32),vv.view(torch.int32)))
      for bad in(raw[:-1],raw+b'X'):
        with self.assertRaises((ValueError,RuntimeError)):decode(base,bad,digest(bad),'a'*64,'b'*64,init,pins)
      with self.assertRaises((ValueError,RuntimeError)):decode(base,raw,digest(raw),'c'*64,'b'*64,init,pins)
