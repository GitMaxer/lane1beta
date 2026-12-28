import torch,pytest
from test_research_subspace_revision import fixture
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.subspace_merge import merge

def test_merge_overlap_basis_and_retract():
    l,c=fixture();x=c(1,[1,0,0,0],0);y=c(2,[1,0,0,0],1);z=c(3,[0,1,0,0],2)
    a=SubspaceRevision(l);a.advance(l,[x],expected_sha256=a.sha256())
    b=SubspaceRevision(l);b.advance(l,[y,z],expected_sha256=b.sha256())
    m,r=merge(l,a,b,left_sha256=a.sha256(),right_sha256=b.sha256())
    full=SubspaceRevision(l);w,_=full.advance(l,[x,y,z],expected_sha256=full.sha256())
    assert r["union_rank"]==2 and torch.equal(m.basis.solve().to(w),w)
    w1,_=m.advance(l,[],retract=[y],expected_sha256=m.sha256(),compact=True)
    w2,_=full.advance(l,[],retract=[y],expected_sha256=full.sha256(),compact=True)
    assert torch.equal(w1,w2)

def test_overlap_refused_without_mutation():
    l,c=fixture();x=c(1,[1,0,0,0],0);a=SubspaceRevision(l);a.advance(l,[x],expected_sha256=a.sha256());h=a.sha256()
    with pytest.raises(ValueError):merge(l,a,a,left_sha256=h,right_sha256=h)
    assert a.sha256()==h
