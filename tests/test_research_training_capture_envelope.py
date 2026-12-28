import hashlib,pytest,torch
from test_research_subspace_revision import fixture
from ziwago.research.training_capture_envelope import encode,decode
from ziwago.research.subspace_revision import receipt,SubspaceRevision

def test_original_capture_exact_restart():
    l,c=fixture();x=c(1,[1,0,0,0],0);y=c(2,[1,1,0,0],1)
    raw,h=encode(x);z=decode(l,raw,expected_sha256=h,expected_receipt_sha256=receipt(x))
    assert receipt(z)==receipt(x) and encode(z)==(raw,h)
    rev=SubspaceRevision(l);rev.advance(l,[x,y],expected_sha256=rev.sha256())
    w,_=rev.advance(l,[],retract=[z],expected_sha256=rev.sha256(),compact=True)
    ref=SubspaceRevision(l);w0,_=ref.advance(l,[y],expected_sha256=ref.sha256())
    assert torch.equal(w,w0)

def test_rehashed_tamper_and_coordinate_veto():
    l,c=fixture();x=c(1,[1,0,0,0],0);raw,h=encode(x)
    bad=raw[:-1]+bytes([raw[-1]^1])
    with pytest.raises(ValueError):decode(l,bad,expected_sha256=h,expected_receipt_sha256=receipt(x))
    with pytest.raises(ValueError):decode(l,bad,expected_sha256=hashlib.sha256(bad).hexdigest(),expected_receipt_sha256=receipt(x))
    with pytest.raises(ValueError):decode(l,raw,expected_sha256=h,expected_receipt_sha256=receipt(c(2,[1,0,0,0],0)))
    l.architecture_id="changed"
    with pytest.raises(ValueError):decode(l,raw,expected_sha256=h,expected_receipt_sha256=receipt(x))
