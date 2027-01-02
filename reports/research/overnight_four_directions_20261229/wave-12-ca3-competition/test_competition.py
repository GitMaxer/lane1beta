import torch,pytest
from competition import *
from local_rules import storkey_step,storkey,event_balanced
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus

@pytest.mark.parametrize('seed',[1,2,3])
def test_native_recurrence_parity(seed):
    h=Hippocampus(HippocampusCfg(n_ca3=32),seed)
    g=torch.Generator().manual_seed(seed)
    xs=torch.rand(8,1,32,generator=g)
    for x in xs:h.ca3_store(x)
    b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,xs,xs,list(range(8)))
    for i,x in enumerate(xs):
        h.tick_n=i;h._ach=.4;h.adenosine=.1
        y=h.ca3_retrieve(x)
        n=h.last_ca3_metrics['n_steps']
        z,m,_=retrieve(b,x,n,'stock')
        assert torch.equal(y,z) and m==h.last_ca3_metrics

def test_projection_duplicate_singular_finite():
    x=torch.tensor([[1.,-1.,1.,-1.],[1.,-1.,1.,-1.]])
    w=project(x)
    assert torch.all(w.diag()==0) and torch.allclose(w,w.T) and torch.isfinite(w).all()

@pytest.mark.parametrize('seed',[0,1,2])
def test_storkey_exact_pair_exclusion(seed):
    g=torch.Generator().manual_seed(seed);x=bipolar(torch.rand(16,generator=g))
    w=torch.rand(16,16,generator=g);w=nodiag((w+w.T)*.5)
    y=storkey_step(w,x);expected=w.clone()
    for i in range(len(x)):
        for j in range(len(x)):
            if i==j:continue
            k=[k for k in range(len(x)) if k not in (i,j)]
            hi=(w[i,k]*x[k]).sum();hj=(w[j,k]*x[k]).sum()
            expected[i,j]+=(x[i]*x[j]-x[i]*hj-hi*x[j])/len(x)
    assert torch.allclose(y,expected,atol=1e-6) and torch.all(y.diag()==0)

def test_storkey_does_not_modify_old():
    x=bipolar(torch.tensor([1.,0.,1.,0.]));w=torch.zeros(4,4);before=w.clone();out=storkey_step(w,x)
    assert torch.equal(w,before) and torch.equal(out,nodiag(torch.outer(x,x)/4))

def test_event_balanced_repeat_invariance():
    a=dict(pair=0,phase='source',cue=[1.,0.,1.,0.],code=[1.,-1.,1.,-1.])
    b=dict(pair=0,phase='motor',cue=[0.,1.,0.,1.],code=[-1.,1.,-1.,1.])
    c=dict(pair=1,phase='source',cue=[1.,1.,0.,0.],code=[1.,1.,-1.,-1.])
    d=dict(pair=1,phase='motor',cue=[1.,1.,0.,0.],code=[1.,1.,-1.,-1.])
    assert torch.allclose(event_balanced([a,b,c,d],[0,1],.5),event_balanced([a]*7+[b]*11+[c,d],[0,1],.5))

def test_noisy_reproducibility_and_zero():
    x=torch.tensor([[0.,1.,2.,3.]])
    assert torch.equal(noisy(x,0.,1),x) and torch.equal(noisy(x,.2,1),noisy(x,.2,1))
    assert not torch.equal(noisy(x,.2,1),noisy(x,.2,2))
    assert noisy(x,.2,1).min()>=0

def test_unique_score_rejects_identical_anchor():
    anchors=torch.tensor([[1.,-1.,1.,-1.],[1.,-1.,1.,-1.]])
    r=score(torch.tensor([[1.,0.,1.,0.]]),anchors,0)
    assert r['winners']==[0,1] and not r['unique'] and r['margin']==0.
