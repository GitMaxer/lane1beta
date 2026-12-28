import hashlib,pytest,torch
from ziwago.research.adaptive_certified_keys import AdaptiveCertifiedKeys
from ziwago.research.adaptive_key_archive import pack,restore
def test_bound_archive_tamper_and_roundtrip():
    x=torch.nn.functional.normalize(torch.randn(16,224,generator=torch.Generator().manual_seed(7)),dim=1)
    a=AdaptiveCertifiedKeys(x,.075);s=hashlib.sha256(x.numpy().tobytes()).hexdigest();b=pack(a,s);d=hashlib.sha256(b).hexdigest();r=restore(b,d,s)
    assert pack(r,s)==b
    for q in x:
        assert all(torch.equal(v,w) for v,w in zip(a.bounds(q),r.bounds(q)))
    with pytest.raises(ValueError):restore(b[:-1]+bytes([b[-1]^1]),d,s)
    with pytest.raises(ValueError):restore(b,d,'0'*64)
    with pytest.raises(ValueError):restore(b+b'?',hashlib.sha256(b+b'?').hexdigest(),s)
