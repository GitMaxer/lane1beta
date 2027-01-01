import copy
import numpy as np
import torch
import pytest
from ziwago.core.dendrite import DendriticTree
from .branch_codec import BranchCodec

def test_temporal_inverse_real_tree():
    t=DendriticTree(16,128,seed=27600); c=BranchCodec.fit(t,tuple(range(128)))
    f=np.random.default_rng(42).random(128);d,s=c.schedule(f,.9)
    assert c.ticks==19 and abs(d.sum()-.9)<1e-6
    b=np.random.default_rng(43).uniform(-.02,.02,d.shape).astype('f4')
    pre=[];post=[]
    for i in range(c.ticks):
        pre.append(t.branch_v[0].numpy().copy());t.step(torch.from_numpy((b[i]+d[i])[None]),torch.zeros((1,16)),dt=1.)
        post.append(t.branch_v[0].numpy().copy())
    rec=c.recover(t,pre,post,b,1.,s)
    assert np.max(abs(rec-f))<.01
    for mode in ('collapsed','sham'):
        a,_=c.schedule(f,.9,mode=mode);assert abs(a.sum()-.9)<1e-6

def test_fail_closed():
    t=DendriticTree(16,128,seed=27600); c=BranchCodec.fit(t,(0,1,2))
    with pytest.raises(ValueError):c.schedule(np.ones(128),.1)
    with pytest.raises(ValueError):c.schedule(np.zeros(128),.1)
    with pytest.raises(ValueError):BranchCodec.fit(t,(0,0))
    with pytest.raises(ValueError):BranchCodec.fit(t,(128,))
    t.w_syn[0,c.electrodes[0]]+=.001
    with pytest.raises(ValueError):c.verify(t)
    t.w_syn.zero_()
    with pytest.raises(ValueError):BranchCodec.fit(t,(0,1))
