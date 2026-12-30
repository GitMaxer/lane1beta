import asyncio,dataclasses,threading
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding
from packed_only import Bank,build_record
def binding(row=1):return Binding(row,"source","1"*64,"2"*64)
def test_zero_exactness_and_scope():
 b=binding();r=build_record(b,np.zeros(516,np.float32),"int4");assert r.packed is None and r.exact
 owner=object();bank=Bank(owner,"3"*64,(1,),[r]);assert bank.payload_bytes==0
 v,e,x=bank.lookup(owner,"3"*64,(1,),b);assert not v.any()and e==0 and x
 assert bank.lookup(owner,"3"*64,(2,),b)is None and bank.lookup(object(),"3"*64,(1,),b)is None
 bank.close();assert bank.lookup(owner,"3"*64,(1,),b)is None
def test_corrupt_and_exact():
 b=binding();v=np.linspace(0,1,516,dtype=np.float32)
 r=build_record(b,v,"int4");assert not r.exact
 with pytest.raises(ValueError):dataclasses.replace(r,exact=True).decode()
 with pytest.raises(ValueError):dataclasses.replace(r,original_sha="8"*64).decode()
 r=build_record(b,v,"fp32");assert r.exact and np.array_equal(r.decode()[0],v)
def test_foreign_thread_and_task():
 b=binding();o=object();r=build_record(b,np.zeros(516),"int4");bank=Bank(o,"3"*64,(1,),[r]);results=[]
 t=threading.Thread(target=lambda:results.append(bank.lookup(o,"3"*64,(1,),b)));t.start();t.join();assert results==[None]
 async def check():assert bank.lookup(o,"3"*64,(1,),b)is None
 asyncio.run(check())
def test_negative_zero_exact_mask_and_limits():
 b=binding();v=np.zeros(516,np.float32);v[0]=-0.;r=build_record(b,v,"fp32");assert r.packed is None and len(r.zero_mask)==65 and r.exact and r.decode()[0].tobytes()==v.tobytes()
 with pytest.raises(ValueError):Bank(object(),"3"*64,(1,),[r,r])
 with pytest.raises(ValueError):Bank(object(),"3"*64,(1,),[r],max_bytes=1)
