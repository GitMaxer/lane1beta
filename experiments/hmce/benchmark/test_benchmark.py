import numpy as np
import benchmark as b

def test_cohorts_and_shift():
    p=b.make(6031,8,'independent');f,c,t=[set(p[i][2]) for i in ('fit','cal','test_held')];assert not f&c and not f&t and not c&t
    for k in ('fit','cal','test_known'):assert np.all((p[k][3]+p[k][4])%3!=0)
    assert np.all((p['test_held'][3]+p['test_held'][4])%3==0)
    assert set(p['test_gallery'][2]).isdisjoint(p['test_unknown'][2])

def test_equal_storage_and_deterministic_outputs():
    p=b.make(6031,8,'independent');enc=[b.Encoder(m,8,p['fit'],p['cal'],6031) for m in b.MODES];assert len({x.bytes() for x in enc})==1
    for e in enc:
        a=e.encode(p['test_held'][0]);assert a.shape==(192,64) and a.dtype==np.float32 and np.isfinite(a).all();assert np.array_equal(a,e.encode(p['test_held'][0]))
    forced=enc[1].encode(p['test_held'][0]);assert np.all(forced.reshape(-1,8,8).sum(2)==1)

def test_fold_collisions_explicit():
    x=np.zeros((2,8,8),np.float32);x[0,:,0]=1;x[1,:,4]=1;assert np.array_equal(b.fold(x.reshape(2,-1),4,8)[0],b.fold(x.reshape(2,-1),4,8)[1])
