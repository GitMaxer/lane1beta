import copy
import pytest,torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from pathway import gain,retrieve
from ca1 import fit,residual,threshold
def h():
 return Hippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64),seed=7)
@pytest.mark.parametrize('ach',[.125,.5,.875])
@pytest.mark.parametrize('ado',[0.,.4])
def test_native_exact(ach,ado):
 a=h()
 for i in range(4):a.step(torch.randn(1,16,generator=torch.Generator().manual_seed(i)),ach=.5,adenosine=0.,learn=True)
 cue=torch.relu(torch.randn(1,64,generator=torch.Generator().manual_seed(7)));a._ach=ach;a.adenosine=ado
 b=copy.deepcopy(a);x=a.ca3_retrieve(cue);y,_=retrieve(b,cue)
 assert torch.equal(x,y) and a.last_ca3_metrics==b.last_ca3_metrics
def test_empty_recurrence():
 a=h();a._ach=.875;a.adenosine=0.;cue=torch.randn(1,64,generator=torch.Generator().manual_seed(7))
 x,_=retrieve(a,cue,slope=0.);y,_=retrieve(a,cue,slope=2.)
 assert torch.equal(x,y)
def test_preserve_weights_and_cue():
 a=h();a.step(torch.randn(1,16),ach=.5,adenosine=0.,learn=True);a._ach=.875
 x=torch.rand(1,64);orig=x.clone();w=[getattr(a,k).clone() for k in ('w_ca3','w_ca3_seq','w_ca3_assoc')]
 retrieve(a,x,slope=2.)
 assert torch.equal(x,orig) and all(torch.equal(v,getattr(a,k)) for v,k in zip(w,('w_ca3','w_ca3_seq','w_ca3_assoc')))
@pytest.mark.parametrize('ach,slope',[(-1,1),(3,1),(.5,-1),(.5,3),(float('nan'),1)])
def test_bad_gain(ach,slope):
 with pytest.raises(ValueError):gain(ach,slope)
def test_centered_gain():
 assert gain(.5,2)==1 and gain(.125,2)==1.75 and gain(.875,2)==.25
def test_ca1_no_direct_copy():
 rows=[dict(ca3=[1,0,1,0],ec=[1.,0.]),dict(ca3=[0,1,0,1],ec=[0.,1.])]
 w=fit(rows);a=residual(w,rows[0]['ca3'],rows[0]['ec']);b=residual(w,rows[0]['ca3'],rows[1]['ec'])
 assert a<b and threshold([.1,.2,.3])==.3
