"""Actual Torch stored ZIP chunks and streaming archive rejection."""
import torch,pytest,hashlib
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta

def test_exact_stream_archive_shifted_ids(tmp_path):
    b=tmp_path/"base.pt";t=tmp_path/"target.pt";d=tmp_path/"delta";r=tmp_path/"restored.pt"
    x=torch.randn(32768,generator=torch.Generator().manual_seed(7));y=x.clone();y[:12]+=1
    torch.save({"x":x,"other":torch.ones(32)},b);torch.save({"new":torch.ones(9),"x":y,"other":torch.ones(32)},t)
    s=create_stream_delta(b,t,d,chunk_size=65536);kw={k:s[k] for k in ("base_sha256","target_sha256","archive_sha256")}
    kw={"trusted_base_sha256":kw["base_sha256"],"trusted_target_sha256":kw["target_sha256"],"trusted_delta_sha256":kw["archive_sha256"]}
    assert reconstruct_stream_delta(b,d,r,**kw)["sha256"]==s["target_sha256"] and r.read_bytes()==t.read_bytes()
    with pytest.raises(FileExistsError):reconstruct_stream_delta(b,d,r,**kw)
    bad=tmp_path/"bad";data=d.read_bytes();bad.write_bytes(data+b"x");kw["trusted_delta_sha256"]=hashlib.sha256(data+b"x").hexdigest()
    with pytest.raises(ValueError):reconstruct_stream_delta(b,bad,tmp_path/"bad-output",**kw)
    assert not (tmp_path/"bad-output").exists()

def test_stream_bound(tmp_path):
    b=tmp_path/"b";t=tmp_path/"t";torch.save(torch.ones(4),b);torch.save(torch.ones(4),t)
    with pytest.raises(ValueError):create_stream_delta(b,t,tmp_path/"d",chunk_size=1)
    with pytest.raises(ValueError):create_stream_delta(b,t,tmp_path/"d",max_size=4)


def test_neighbor_search_never_worse_and_exact(tmp_path):
    b=tmp_path/"base.pt";t=tmp_path/"target.pt"
    x=torch.randn(32768,generator=torch.Generator().manual_seed(7));y=x.clone();y[:1024]+=.01
    torch.save({"x":x,"other":torch.ones(32)},b);torch.save({"new":torch.ones(9),"x":y,"other":torch.ones(32)},t)
    a=create_stream_delta(b,t,tmp_path/"baseline",chunk_size=65536)
    s=create_stream_delta(b,t,tmp_path/"neighbor",chunk_size=65536,adjacent_refs=True)
    assert s["archive_bytes"]<=a["archive_bytes"]
    reconstruct_stream_delta(b,tmp_path/"neighbor",tmp_path/"restored",trusted_base_sha256=s["base_sha256"],trusted_target_sha256=s["target_sha256"],trusted_delta_sha256=s["archive_sha256"])
    assert (tmp_path/"restored").read_bytes()==t.read_bytes()
