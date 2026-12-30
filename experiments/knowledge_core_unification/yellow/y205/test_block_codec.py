from dataclasses import replace
import numpy as np
import pytest
from qualified_read import Binding
from qualified_read.codec import pack
from block_codec import encode,Elided
B=Binding(1,"source","1"*64,"2"*64)
def test_modes_and_sign():
 for mode in ("fp32","fp16","int8","int4"):
  x=np.zeros(516,np.float32);x[:128:2]=-0.;x[128:384]=np.linspace(-1.,1.,256,dtype=np.float32);x[512:]=[0.,-0.,.1,-.1]
  p=pack(B,x,mode);q=encode(p);assert type(q)is Elided and q.expand()==p and q.decode().tobytes()==p.decode().tobytes() and q.body_bytes()<p.body_bytes()
def test_no_saving():
 x=np.ones(516,np.float32)
 for m in ("fp32","fp16","int8","int4"):assert type(encode(pack(B,x,m)))is type(pack(B,x,m))
def test_malformed():
 x=np.zeros(516,np.float32);x[128]=.5;q=encode(pack(B,x,"int4"));assert type(q)is Elided
 for v in (replace(q,mask=255),replace(q,payload=q.payload+b"x"),replace(q,payload=q.payload[:-1]),replace(q,digest="0"*64)):
  with pytest.raises(ValueError):v.expand()
