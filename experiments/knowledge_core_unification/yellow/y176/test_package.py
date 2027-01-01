import asyncio,threading
import numpy as np
import pytest
import torch
from qualified_read import Binding,Bank,build_record,CPUScoreLease
from qualified_read.score import raw_sha
def setup():
 o=object();W=torch.zeros((516,3),dtype=torch.float32);W[0,0]=1.;W[0,1]=-1.;b=Binding(0,"s","1"*64,"2"*64);r=build_record(b,np.zeros(516,np.float32),"int4");rev=raw_sha(W);bank=Bank(o,rev,(1,),[r]);lease=CPUScoreLease(o,W,[0,1,2],rev,(1,),bank);base=torch.zeros(516);base[0]=1;return o,W,b,rev,bank,lease,base
def test_score_exact_and_scope():
 o,W,b,rev,bank,L,base=setup();v=L.score(o,W,rev,(1,),b,base);assert v.allowed and v.exact and v.matmuls==1 and torch.equal(v.scores,base@W)
 assert L.score(object(),W,rev,(1,),b,base)is None and L.score(o,W,rev,(2,),b,base)is None
 assert L.score(o,W.clone(),rev,(1,),b,base)is None
 assert L.score(o,W,rev,(1,),Binding(0,"wrong","1"*64,"2"*64),base)is None
 L.close();bank.close();assert L.score(o,W,rev,(1,),b,base)is None
def test_actual_version_revokes():
 o,W,b,rev,bank,L,base=setup();W.add_(1)
 assert L.score(o,W,rev,(1,),b,base)is None
 with pytest.raises(ValueError):L.close()
 bank.close()
def test_foreign_execution():
 o,W,b,rev,bank,L,base=setup();a=[]
 t=threading.Thread(target=lambda:a.append(L.score(o,W,rev,(1,),b,base)));t.start();t.join();assert a==[None]
 async def check():assert L.score(o,W,rev,(1,),b,base)is None
 asyncio.run(check());L.close();bank.close()
def test_wrong_vocab_and_digest():
 o,W,b,rev,bank,L,base=setup()
 with pytest.raises(ValueError):CPUScoreLease(o,W,[0,2,1],rev,(1,),bank)
 with pytest.raises(ValueError):CPUScoreLease(o,W,[0,1,2],"3"*64,(1,),bank)
 L.close();bank.close()
def test_byte_change_outside_version_detected_on_close():
 o,W,b,rev,bank,L,base=setup();W.data[0,0]=2.
 with pytest.raises(ValueError):L.close()
 bank.close()
