import torch,pytest
from coordinate import aligned,retrieve_aligned
from stable import fit,scores
from budget import choose,mismatch_for,admit
from test_pathway import h
def test_internal_mean_and_bipolar():
 x=torch.tensor([[0.,1.,2.,3.]])
 for k in ('center','bipolar'):
  y=aligned(x,k)
  assert torch.allclose(y.square().mean(),x.square().mean()) and torch.equal(y>0,x>=x.mean())
 assert torch.equal(aligned(torch.ones(1,4),'bipolar'),torch.ones(1,4))
def test_raw_alignment_parity():
 a=h()
 for i in range(3):a.step(torch.randn(1,16,generator=torch.Generator().manual_seed(i)),ach=.5,adenosine=0.,learn=True)
 x=torch.rand(1,64);a._ach=.875;a.adenosine=0.;p=a.ca3_retrieve(x);q,_=retrieve_aligned(a,x,'raw')
 assert torch.equal(p,q)
def test_stable_predictors_bounded_and_finite():
 rows=[dict(ca3=[1,0,1,0],ec=[1.,0.]),dict(ca3=[0,1,0,1],ec=[0.,1.])]
 m=fit(rows);a=scores(m,rows[0]);b=scores(m,dict(ca3=rows[0]['ca3'],ec=rows[1]['ec']))
 assert a['ca3']<b['ca3'] and a['ec_subspace']<1e-8
@pytest.mark.parametrize('m,p',[(0,1),(1,2),(2,3),(3,4),(4,4)])
def test_budget(m,p):
 assert choose(m,[1,2,3,4])==p
 assert choose(m,[1,2,3,4],ne=.875)==min(4,p+1)
 assert mismatch_for(p)>=0
def test_returned_only():
 w={1:'a',2:'b'}
 assert admit([2],'a',w,{'a':1}) is None
 assert admit([2,1],'a',w,{'a':1})==1
 assert admit([1],'a',w,{'a':2}) is None
 assert admit([1],'unknown',w,{}) is None
