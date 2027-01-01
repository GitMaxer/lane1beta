import threading
import numpy as np
import pytest
import torch
from qualified_read import Binding,Bank,build_record,freeze,CompactBank,CPUScoreLease
from qualified_read.score import raw_sha
def setup():
 o=object();W=torch.zeros((516,3));W[0,0]=1;rev=raw_sha(W);ep=(1,2)
 b=[Binding(i,"r"+str(i),"1"*64,"2"*64)for i in range(6)]
 z=np.zeros(516,np.float32);sz=z.copy();sz[1]=-0.;x=np.linspace(-.2,.3,516,dtype=np.float32)
 rows=[build_record(p,v,m)for p,v,m in zip(b,(z,sz,x,x,x,x),("int4","int4","int4","int8","fp16","fp32"))]
 bank=Bank(o,rev,ep,rows);data,h=freeze(bank,o,rev,ep,version=2);compact=CompactBank(data,h,o,rev,ep,b)
 return o,W,rev,ep,b,bank,compact,data,h
def test_all_modes_and_immutable_offsets():
 o,W,rev,ep,b,bank,C,data,h=setup()
 for k in b:
  a,e,x=bank.lookup(o,rev,ep,k);aa,ee,xx=C.lookup(o,rev,ep,k);assert a.tobytes()==aa.tobytes() and e==ee and x==xx
  assert not aa.flags.writeable
 with pytest.raises(ValueError):C._rows.setflags(write=True)
 with pytest.raises(ValueError):C._offsets.setflags(write=True)
 assert C.snapshot_bytes(o,rev,ep)==(data,h)
 assert C.byte_storage==len(data)+8*len(b)
 C.close();bank.close()
def test_scope_and_score_lease():
 o,W,rev,ep,b,bank,C,data,h=setup();L=CPUScoreLease(o,W,[0,1,2],rev,ep,C);base=torch.ones(516)
 r=L.score(o,W,rev,ep,b[0],base);assert r.allowed and r.exact and torch.equal(r.scores,base@W)
 assert C.lookup(o,rev,(1,3),b[0])is None and C.lookup(object(),rev,ep,b[0])is None
 assert C.lookup(o,rev,ep,Binding(0,"bad","1"*64,"2"*64))is None
 assert C.lookup(o,rev,ep,Binding(0,"r0","1"*64,"3"*64))is None
 assert C.lookup(o,rev,ep,Binding(100,"r100","1"*64,"2"*64))is None
 seen=[];t=threading.Thread(target=lambda:seen.append(C.lookup(o,rev,ep,b[0])));t.start();t.join();assert seen==[None]
 L.close();C.close();bank.close();assert C.lookup(o,rev,ep,b[0])is None
def test_bad_input_and_v1_refusal():
 o,W,rev,ep,b,bank,C,data,h=setup();v1,h1=freeze(bank,o,rev,ep)
 with pytest.raises(ValueError):CompactBank(v1,h1,o,rev,ep,b)
 with pytest.raises(ValueError):CompactBank(data[:-1],h,o,rev,ep,b)
 with pytest.raises(ValueError):CompactBank(data,h,o,rev,ep,b[:-1])
 C.close();bank.close()
