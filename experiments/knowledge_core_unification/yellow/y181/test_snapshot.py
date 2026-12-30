import hashlib,struct,threading
import numpy as np
import pytest
from qualified_read import Binding,Bank,build_record,freeze,restore
from qualified_read.snapshot import HEADER,RECORD,digest
def setup():
 o=object();rev="4"*64;ep=(1,2);b=[Binding(i,"s"+str(i),"1"*64,"2"*64)for i in range(6)]
 z=np.zeros(516,np.float32);sz=z.copy();sz[1]=-0.;x=np.linspace(-.2,.3,516,dtype=np.float32)
 rows=[build_record(p,v,m)for p,v,m in zip(b,(z,sz,x,x,x,x),("int4","int4","int4","int8","fp16","fp32"))]
 bank=Bank(o,rev,ep,rows);return o,rev,ep,b,rows,bank
def test_canonical_roundtrip_all_modes():
 o,rev,ep,b,rows,bank=setup();data,h=freeze(bank,o,rev,ep);o2=object();other=restore(data,h,o2,rev,ep,b)
 assert other.payload_bytes==bank.payload_bytes
 for q in b:
  a,e,x=bank.lookup(o,rev,ep,q);aa,ee,xx=other.lookup(o2,rev,ep,q)
  assert a.tobytes()==aa.tobytes() and e==ee and x==xx
 assert freeze(other,o2,rev,ep)==(data,h)
 assert other.lookup(o,rev,ep,b[0])is None
 bank.close();other.close()
def test_corrupt_wrong_scope_and_inventory():
 o,rev,ep,b,rows,bank=setup();data,h=freeze(bank,o,rev,ep);bad=bytearray(data);bad[-50]^=1
 with pytest.raises(ValueError):restore(bytes(bad),h,o,rev,ep,b)
 with pytest.raises(ValueError):restore(data,h,o,rev,(1,3),b)
 with pytest.raises(ValueError):restore(data,h,o,"5"*64,ep,b)
 with pytest.raises(ValueError):restore(data,h,o,rev,ep,b[:-1])
 with pytest.raises(ValueError):freeze(bank,object(),rev,ep)
 bank.close()
def test_rehashed_malformed_rejected():
 o,rev,ep,b,rows,bank=setup();data,h=freeze(bank,o,rev,ep)
 # Simulate trusted digest supplied for structurally malformed data.
 body=bytearray(data[:-32]);body[HEADER.size+8*len(ep)+6]=255;bad=bytes(body)+hashlib.sha256(body).digest()
 with pytest.raises(ValueError):restore(bad,digest(bad),o,rev,ep,b)
 body=bytearray(data[:-32]);body[13]=1;bad=bytes(body)+hashlib.sha256(body).digest()
 with pytest.raises(ValueError):restore(bad,digest(bad),o,rev,ep,b)
 bank.close()
def test_foreign_thread_freeze():
 o,rev,ep,b,rows,bank=setup();seen=[]
 def attempt():
  try:freeze(bank,o,rev,ep)
  except ValueError:seen.append(True)
 t=threading.Thread(target=attempt);t.start();t.join();assert seen==[True]
 bank.close()
def test_rehashed_negative_zero_metadata_and_unbounded_expected():
 o,rev,ep,b,rows,bank=setup();data,h=freeze(bank,o,rev,ep)
 body=bytearray(data[:-32]);offset=HEADER.size+8*len(ep)
 # row I, source_len H, mode B, exact B, then scale d
 struct.pack_into("<d",body,offset+8,-0.)
 bad=bytes(body)+hashlib.sha256(body).digest()
 with pytest.raises(ValueError):restore(bad,digest(bad),o,rev,ep,b)
 import itertools
 with pytest.raises(ValueError):restore(data,h,o,rev,ep,itertools.repeat(b[0]))
 bank.close()
