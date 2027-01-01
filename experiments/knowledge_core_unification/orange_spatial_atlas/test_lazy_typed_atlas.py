import numpy as np
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_lazy_typed_atlas import phases,scan,csr,csr_query

def test_counter_phase_prefix_and_batch_invariance():
    a=phases(17,[0,3,200],0,32)
    assert a.tobytes()==np.concatenate((phases(17,[0,3,200],0,7),phases(17,[0,3,200],7,32)),axis=1).tobytes()
    assert a[1].tobytes()==phases(17,[3],0,32)[0].tobytes()
    assert np.max(abs(abs(a)-1))<2e-7
    assert a.tobytes()!=phases(18,[0,3,200],0,32).tobytes()

def test_full_stream_canonical_rank_and_csr():
    p=phases(4,np.arange(67),0,32);q=[(2,18,p[61,2:18]),(0,8,p[3,:8])]
    a,s,*_=scan(67,32,4,q,19,p);b,t,*_=scan(67,32,4,q,19)
    assert np.array_equal(a,b) and s.tobytes()==t.tobytes()
    assert tuple(a[:,0])==(61,3)
    ref,_=csr(np.array([[0,1,2],[0,1,3],[2,0,1]]),4)
    assert np.array_equal(csr_query(ref,0,1),[2,3])
    assert len(csr_query(ref,0,0))==0
