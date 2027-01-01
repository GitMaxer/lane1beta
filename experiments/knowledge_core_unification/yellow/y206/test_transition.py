import hashlib
import numpy as np
import pytest
import torch
from qualified_read import Binding,SourcePair
from qualified_read.score import raw_sha
from transition import family_choice,calibrate_transition_bank
def test_fixed_tie_keeps_original():
 a,f,v=family_choice(1.,.5,[("transition",[0,1,0,0],[1,1.00001,1,1])]);assert f=="original"and np.all(a==.5)
def test_source_only_choice():
 a,f,v=family_choice(0.,0.,[("transition",[0,1,0,0],[0,.1,.2,.3]),("transition_rate",[0,1,0,1],[0,.4,.5,.6])]);assert f=="transition_rate" and np.array_equal(a,[0,1,0,1])
def test_actual_scope_and_stale():
 x=np.zeros(516,np.float32);y=x.copy();x[128]=1.;W=torch.zeros((516,3));W[128,0]=1.;W[128,1]=-1.
 b=Binding(0,"s",hashlib.sha256(y.tobytes()).hexdigest(),"2"*64);p=SourcePair(b,0,x,y);owner=object();rev=raw_sha(W)
 bank,r=calibrate_transition_bank(owner,W,rev,(1,),[p]);assert r[0]["source_margin"]>=r[0]["baseline_margin"] and bank.lookup(owner,rev,(2,),b)is None
 bank.close();W.add_(1)
 with pytest.raises(ValueError):calibrate_transition_bank(owner,W,rev,(1,),[p])

def test_malformed_projector_refused_before_hash():
 for w in (None,torch.zeros((12,3)),torch.zeros((516,3),dtype=torch.float64),torch.zeros((3,516)).T):
  with pytest.raises(ValueError):calibrate_transition_bank(object(),w,"1"*64,(1,),[])
