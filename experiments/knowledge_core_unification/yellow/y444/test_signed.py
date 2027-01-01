import numpy as np
import torch
import pytest
from ziwago.core.dendrite import DendriticTree
from .signed import SignedBranchCodec,global_schedule
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec

def test_negative_branch_admission_and_inverse():
 t=DendriticTree(16,128,seed=27600);t.w_syn[0]=-t.w_syn[0].abs()
 with pytest.raises(ValueError):BranchCodec.fit(t,tuple(range(16)))
 c=SignedBranchCodec.fit(t,tuple(range(16)));assert c.gains[0]<0
 f=np.zeros(128);f[:16]=np.linspace(.1,1.,16);d,s=c.schedule(f,.9);sh,_=c.schedule(f,.9,mode='slot_sham')
 assert np.array_equal(np.sort(np.abs(d),axis=1),np.sort(np.abs(sh),axis=1))
 assert np.any(d<0)
 base=np.zeros_like(d);before=[];after=[]
 for x in d:
  before.append(t.branch_v[0].numpy().copy());t.step(torch.from_numpy(x[None]),torch.zeros((1,16)),dt=1.);after.append(t.branch_v[0].numpy().copy())
 assert np.max(abs(c.recover(t,before,after,base,1.,s)-f))<.001
 t.w_syn[0].zero_()
 with pytest.raises(ValueError):c.verify(t)
