import numpy as np
from .benchmark_mhealth_context import windows,split,grid_shares,factor_design,accuracy

def test_disjoint_windows_and_fit_only_relative_context_weights():
    rng=np.random.default_rng(5501);data=rng.normal(size=(500,10));data[:,-1]=1.
    before=windows(data);assert len(before)==4
    changed=data.copy();changed[50:100,:9]+=100
    after=windows(changed)
    assert np.array_equal(before[0][2],after[0][2]) and not np.array_equal(before[0][3],after[0][3])
    rows=[]
    for actor in range(1,7):
        for activity in (1,2,3):
            for i in range(4):rows.append((actor,activity,i,rng.normal(size=(3,6)),rng.normal(size=(3,6))))
    (a,_),(b,_),(c,_)=split(rows,(range(1,3),range(3,5),range(5,7)),1,5501)
    assert set(a.groups).isdisjoint(b.groups)and set(b.groups).isdisjoint(c.groups)
    w=grid_shares(a);np.testing.assert_allclose(w.sum(1),1.);assert (w>=0).all()
    z=factor_design(c);assert 0<=accuracy(np.sum(z*w[c.context],axis=1),c)<=1

def test_missing_device_is_not_used_even_if_original_source_changes():
    from .benchmark_mhealth_missing_context import mask_target,missing_grid
    from .relative_orientation import RelativeBatch
    rng=np.random.default_rng(5507);a=rng.normal(size=(90,18));b=rng.normal(size=(90,18));c=np.arange(90)%3
    x=RelativeBatch(a,b,c,tuple(f'g{i//9}'for i in range(len(a))),'fit')
    masked=mask_target(x);updated=a.reshape(-1,3,6).copy();updated[np.arange(len(a)),c]+=10000
    y=mask_target(RelativeBatch(updated.reshape(-1,18),b,c,x.groups,'fit'))
    assert np.array_equal(masked.near,y.near)
    w=missing_grid(masked);assert np.array_equal(np.diag(w),np.zeros(3))
    np.testing.assert_allclose(w.sum(1),1.)
