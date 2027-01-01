import hashlib
import numpy as np
import pytest
from qualified_read import Binding,Bank,build_record,freeze,restore
from qualified_read.snapshot import HEADER,digest
def setup():
 o=object();rev="4"*64;ep=(1,2);b=[Binding(i,"s"+str(i),"1"*64,"2"*64)for i in range(6)]
 z=np.zeros(516,np.float32);sz=z.copy();sz[1]=-0.;x=np.linspace(-.2,.3,516,dtype=np.float32)
 rows=[build_record(p,v,m)for p,v,m in zip(b,(z,sz,x,x,x,x),("int4","int4","int4","int8","fp16","fp32"))]
 bank=Bank(o,rev,ep,rows);return o,rev,ep,b,rows,bank
def test_v2_roundtrip_and_v1_migration():
 o,rev,ep,b,rows,bank=setup();v1,h1=freeze(bank,o,rev,ep);v2,h2=freeze(bank,o,rev,ep,version=2);assert len(v1)-len(v2)==64*len(b)
 r=restore(v2,h2,o,rev,ep,b);assert freeze(r,o,rev,ep,version=2)==(v2,h2)and freeze(r,o,rev,ep)==(v1,h1)
 for k in b:
  a,e,x=bank.lookup(o,rev,ep,k);aa,ee,xx=r.lookup(o,rev,ep,k);assert a.tobytes()==aa.tobytes()and e==ee and x==xx
 r.close();bank.close()
def test_v2_truncated_or_stale():
 o,rev,ep,b,rows,bank=setup();v2,h2=freeze(bank,o,rev,ep,version=2)
 with pytest.raises(ValueError):restore(v2,h2,o,rev,(1,3),b)
 with pytest.raises(ValueError):restore(v2[:-1],h2,o,rev,ep,b)
 with pytest.raises(ValueError):freeze(bank,o,rev,ep,version=3)
 body=bytearray(v2[:-32]);body[HEADER.size+8*len(ep)+6]=255;bad=bytes(body)+hashlib.sha256(body).digest()
 with pytest.raises(ValueError):restore(bad,digest(bad),o,rev,ep,b)
 bank.close()
