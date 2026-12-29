import torch,pytest
from span_credit import span_direction
def test_exact_two_row_span():
    p=torch.tensor([1.,0.,0.]);q=torch.tensor([0.,1.,0.]);x=torch.tensor([1.,1.,2.])
    y,m=span_direction(x,[p,q]);assert m['rank']==2 and m['applied']
    assert float(y@p)==float(y@q)==0 and abs(m['self_ratio']-1.)<1e-6
def test_rank_defect_and_same_direction():
    x=torch.tensor([1.,1.,1.]);p=torch.tensor([1.,0.,0.])
    y,m=span_direction(x,[p,2*p]);assert m['rank']==1 and abs(float(y@p))<1e-7
def test_degenerate_no_amplification():
    x=torch.tensor([1.,0.,0.]);y,m=span_direction(x,[x])
    assert not y.count_nonzero() and m['scale']==1 and m['self_ratio']==0
def test_geometric_trust_current_credit():
    x=torch.tensor([1.,.01]);p=torch.tensor([1.,0.])
    y,m=span_direction(x,[p],trust=True)
    assert m['alpha']<1 and m['scale']<=2.5 and abs(m['self_ratio']-1)<1e-6
    assert float(y@p)>0 # explicit allowed interference, not exact protection
def test_nonpositive_prior_no_change():
    x=torch.tensor([1.,2.,3.]); y,m=span_direction(x,[-x])
    assert not m['applied'] and torch.equal(x,y)
def test_partial_prior_orthogonal_role():
    x=torch.tensor([1.,2.,3.]);p=torch.tensor([1.,0.,0.]);y,m=span_direction(x,[p],alpha=.75,restore_current=False)
    assert abs(float(y@p)-.25)<1e-7
def test_invalid_geometry():
    with pytest.raises(ValueError):span_direction(torch.ones(3),[torch.ones(2)])
    with pytest.raises(ValueError):span_direction(torch.tensor([float('nan')]),[])
