import hashlib,pytest,torch
from test_research_subspace_revision import fixture
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.subspace_archive import encode,decode

def test_archive_restart_and_retraction():
    l,c=fixture();a=c(1,[1,0,0,0],0);b=c(2,[0,1,0,0],1)
    r=SubspaceRevision(l);w,_=r.advance(l,[a,b],expected_sha256=r.sha256())
    raw,h=encode(r);rest=decode(l,raw,expected_sha256=h)
    assert rest.sha256()==r.sha256() and encode(rest)==(raw,h)
    assert torch.equal(rest.basis.solve().to(w),w)
    w1,_=r.advance(l,[],retract=[a],expected_sha256=r.sha256(),compact=True)
    w2,_=rest.advance(l,[],retract=[a],expected_sha256=rest.sha256(),compact=True)
    assert torch.equal(w1,w2) and rest.sha256()==r.sha256()

def test_archive_requires_independent_attestation_and_coordinates():
    l,c=fixture();r=SubspaceRevision(l);r.advance(l,[c(1,[1,0,0,0],0)],expected_sha256=r.sha256())
    raw,h=encode(r);bad=raw[:-1]+bytes([raw[-1]^1])
    with pytest.raises(ValueError):decode(l,bad,expected_sha256=h)
    with pytest.raises(ValueError):decode(l,bad,expected_sha256=hashlib.sha256(bad).hexdigest())
    l.architecture_id="different"
    with pytest.raises(ValueError):decode(l,raw,expected_sha256=h)
