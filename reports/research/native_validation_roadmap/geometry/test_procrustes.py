import pytest
import torch
from procrustes import PairedRead,fit,select_pairs,contrast_bounds,geometry_drift

def t(x):return torch.tensor(x,dtype=torch.float64)
def row(i,x,y,split='fit',group='g',seed=71):return PairedRead(seed,group,str(i),0,None if x is None else t(x),None if y is None else t(y),split)


def test_exact_full_rank_affine_rotation_with_bias():
    X=t([[1,0],[0,1],[-1,-1]])+t([4.,-2.]);Q=t([[0,-1],[1,0]]);Y=(X-t([4.,-2.]))@Q.T+t([10.,1.])
    m,_=fit([row(i,x.tolist(),y.tolist()) for i,(x,y) in enumerate(zip(X,Y))],fit_seed=71)
    assert m.rank==2
    x=t([.7,.3]);y=(x-t([4.,-2.]))@Q.T+t([10.,1.]);w=t([2.,-3.]);b=1.2
    r=contrast_bounds(m,y,w,b)
    assert float(r['identified'])==pytest.approx(float(x@w+b),abs=1e-12)
    assert float(r['radius'])<1e-12


def test_rank_deficient_two_equally_optimal_completions_reverse_margin():
    X=[[-1,0],[1,0]];Y=[[-1,0],[1,0]]
    m,_=fit([row(i,x,y) for i,(x,y) in enumerate(zip(X,Y))],fit_seed=71)
    assert m.rank==1
    y=t([.25,2.]);w=t([1.,3.]);r=contrast_bounds(m,y,w)
    assert float(r['identified'])==pytest.approx(.25)
    assert float(r['radius'])==pytest.approx(6.)
    assert int(r['sign'])==0
    for Q in (t([[1,0],[0,1]]),t([[1,0],[0,-1]])):
        assert torch.equal(t(Y)@Q,t(X))
        assert float(y@Q@w) == pytest.approx(float(r['upper'] if Q[1,1]>0 else r['lower']))


def test_rank_zero_and_train_only_centering():
    train=[row(0,[3,4],[1,2]),row(1,[3,4],[1,2])]
    h=row(2,[900,800],[-1000,900],split='heldout',group='other')
    m,_=fit(train+[h],fit_seed=71)
    assert m.rank==0;assert torch.equal(m.means_pre,t([3,4]));assert torch.equal(m.means_post,t([1,2]))
    r=contrast_bounds(m,t([1,3]),t([2,0]),-.1)
    assert float(r['lower'])==pytest.approx(3.9);assert float(r['upper'])==pytest.approx(7.9);assert int(r['sign'])==1


def test_group_seed_and_missing_abstentions():
    train=[row(0,[1,0],[1,0]),row(1,[2,0],[2,0]),row(2,None,[2,0])]
    _,missing=fit(train,fit_seed=71);assert [r.key for r in missing]==['2']
    with pytest.raises(ValueError,match='group leakage'):fit(train+[row(3,[1,0],[1,0],split='heldout')],fit_seed=71)
    with pytest.raises(ValueError,match='seed leakage'):fit(train+[row(4,[1,0],[1,0],seed=72)],fit_seed=71)
    heldout=[row(3,None,None,split='heldout',group='h',seed=72)]
    good,bad=select_pairs(train+heldout,'heldout',fit_seed=71);assert not good and bad==heldout


def test_equal_group_mass_and_vectorized_contrasts():
    rs=[row(0,[1.,0.],[1,0],group='a'),row(1,[1.,0.],[1,0],group='a'),row(2,[9.,0.],[9,0],group='b')]
    m,_=fit(rs,fit_seed=71);assert torch.equal(m.means_pre,t([5.,0.]))
    y=t([5.,2.]);W=t([[1.,-1.,0.],[0.,0.,1.]])
    r=contrast_bounds(m,y,W,t([0.,0.,.1]))
    assert torch.allclose(r['lower'],t([5.,-5.,-1.9]));assert torch.equal(r['sign'],torch.tensor([1,-1,0]))


def test_raw_geometry_not_cosine_only():
    x=t([[1.,0.],[0.,1.]]);y=2*x
    g=geometry_drift(x,y)
    assert torch.equal(g['paired_cosine'],t([1.,1.]));assert torch.equal(g['post_norm'],t([2.,2.]))
    assert float(g['gram_relative_fro'])==pytest.approx(3.)


def test_bad_data_and_insufficient_events():
    with pytest.raises(ValueError):fit([row(0,[1,0],[1,0]),row(1,None,None)],fit_seed=71)
    with pytest.raises(ValueError):fit([row(0,[1,0],[1,0]),row(1,[float('nan'),0],[1,0])],fit_seed=71)
    m,_=fit([row(0,[1,0],[1,0]),row(1,[2,0],[2,0])],fit_seed=71)
    with pytest.raises(ValueError):contrast_bounds(m,t([1,2]),t([1,2,3]))
    with pytest.raises(ValueError):contrast_bounds(m,t([1,2]),t([1,2]),float('nan'))


def test_rotated_nontrivial_nullspaces_all_sampled_completions_in_envelope():
    g=torch.Generator().manual_seed(927)
    Q=torch.linalg.qr(torch.randn(5,5,generator=g,dtype=torch.float64)).Q
    Y=t([[-2,1,0,0,0],[1,2,0,0,0],[1,-3,0,0,0]])
    X=Y@Q
    m,_=fit([row(i,x.tolist(),y.tolist()) for i,(x,y) in enumerate(zip(X,Y))],fit_seed=71)
    assert m.rank==2
    y=t([.4,-.7,1.,2.,-3.]);w=t([2.,-1.,.3,1.,-.7]);b=.42
    r=contrast_bounds(m,y,w,b)
    for i in range(10):
        C=torch.eye(5,dtype=torch.float64)
        C[2:,2:]=torch.linalg.qr(torch.randn(3,3,generator=g,dtype=torch.float64)).Q
        R=C@Q
        assert torch.allclose(Y@R,X,atol=1e-12,rtol=0.)
        score=float(y@R@w+b)
        assert float(r['lower'])-1e-12<=score<=float(r['upper'])+1e-12


def test_deliberate_truncated_rank_preserves_conditional_uncertainty():
    # Positive but deliberately extremely small second singular value; no
    # favorable completion may classify heldout y along that direction.
    X=t([[-1,-1e-7],[1,-1e-7],[0,2e-7]])
    m,_=fit([row(i,x.tolist(),x.tolist()) for i,x in enumerate(X)],fit_seed=71)
    assert m.rank==1 and 0<float(m.singular[1])<m.cutoff
    r=contrast_bounds(m,t([0,2.]),t([0,3.]))
    assert float(r['lower'])==pytest.approx(-6.);assert float(r['upper'])==pytest.approx(6.);assert int(r['sign'])==0
