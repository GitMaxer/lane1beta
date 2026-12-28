"""Exact native ZIP delta on real torch.save archives."""
import hashlib,io,struct
import torch,pytest
from ziwago.research.cam_checkpoint_trajectory import encode_delta,decode_delta,inspect_delta,encode_delta_v1,_encode_shared,compare_delta_candidates

def sha(x):return hashlib.sha256(x).hexdigest()
def checkpoint(x):
    b=io.BytesIO();torch.save({"weights":x,"other":torch.ones(32),"step":1},b);return b.getvalue()

def test_exact_native_reference_trajectory():
    x=torch.randn(32768,generator=torch.Generator().manual_seed(7));base=checkpoint(x)
    y=x.clone();y[:12]+=1;target=checkpoint(y)
    d=encode_delta(base,target);s=inspect_delta(d)
    assert s["by_mode"]["copy"]["logical_bytes"]>0 and sum(v["logical_bytes"] for k,v in s["by_mode"].items() if k.startswith("xor-"))>0
    assert len(d)<len(target)/10
    rebuilt=decode_delta(base,d,trusted_base_sha256=sha(base),trusted_target_sha256=sha(target),trusted_delta_sha256=sha(d))
    assert rebuilt==target and torch.equal(torch.load(io.BytesIO(rebuilt),weights_only=True)["weights"],y)

@pytest.mark.parametrize("kind",["base","target","delta","trailing","header"])
def test_negative_exact_archive(kind):
    x=torch.arange(1024,dtype=torch.float32);b=checkpoint(x);t=checkpoint(x+1);d=encode_delta(b,t)
    kw=dict(trusted_base_sha256=sha(b),trusted_target_sha256=sha(t),trusted_delta_sha256=sha(d))
    if kind=="base":b=b[:-1]+bytes([b[-1]^1])
    if kind=="target":kw["trusted_target_sha256"]="0"*64
    if kind=="delta":d=d[:-1]+bytes([d[-1]^1])
    if kind=="trailing":d+=b"x";kw["trusted_delta_sha256"]=sha(d)
    if kind=="header":d=d[:8]+struct.pack("<I",0)+d[12:];kw["trusted_delta_sha256"]=sha(d)
    with pytest.raises(ValueError):decode_delta(b,d,**kw)

def test_atomic_file_workflow(tmp_path):
    from ziwago.research.cam_checkpoint_trajectory import create_delta_file,reconstruct_delta_file
    x=torch.arange(16,dtype=torch.float32);b=checkpoint(x);t=checkpoint(x+1)
    bp=tmp_path/"base.pt";tp=tmp_path/"target.pt";dp=tmp_path/"delta.cam";rp=tmp_path/"restored.pt"
    bp.write_bytes(b);tp.write_bytes(t);s=create_delta_file(bp,tp,dp)
    kw=dict(trusted_base_sha256=sha(b),trusted_target_sha256=sha(t),trusted_delta_sha256=s["archive_sha256"])
    assert reconstruct_delta_file(bp,dp,rp,**kw)["sha256"]==sha(t) and rp.read_bytes()==t
    with pytest.raises(FileExistsError):reconstruct_delta_file(bp,dp,rp,**kw)
    assert rp.read_bytes()==t

@pytest.mark.parametrize("policy",["selected","xor_all","selected_planes","independent_planes","independent","v1"])
def test_all_exact_carriers(policy):
    x=torch.randn(128,generator=torch.Generator().manual_seed(7));b=checkpoint(x);t=checkpoint(x+1)
    d=encode_delta_v1(b,t) if policy=="v1" else _encode_shared(b,t,policy)
    assert decode_delta(b,d,trusted_base_sha256=sha(b),trusted_target_sha256=sha(t),trusted_delta_sha256=sha(d))==t

def test_content_copy_across_shifted_storage_ids():
    x=torch.randn(32768,generator=torch.Generator().manual_seed(17));y=torch.randn(16384,generator=torch.Generator().manual_seed(23))
    bb=io.BytesIO();torch.save({"a":x,"b":y},bb);tt=io.BytesIO();torch.save({"new":torch.ones(11),"a":x,"b":y},tt)
    b,t=bb.getvalue(),tt.getvalue();d,candidates=compare_delta_candidates(b,t);s=inspect_delta(d)
    assert s["by_mode"]["copy"]["logical_bytes"]>=x.numel()*4+y.numel()*4
    assert len(d)==min(candidates.values()) and len(d)<len(t)/10
    assert decode_delta(b,d,trusted_base_sha256=sha(b),trusted_target_sha256=sha(t),trusted_delta_sha256=sha(d))==t
