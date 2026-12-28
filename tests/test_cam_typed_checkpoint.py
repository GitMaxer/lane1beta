import numpy as np,torch,hashlib
from ziwago.research.cam_typed_checkpoint import ordered_residual,restore_ordered,attest_typed_storages

def test_exact_all_word_patterns_signed_zero_nan():
    g=np.random.default_rng(59)
    for width in (2,4):
        dt=np.dtype("<u"+str(width));a=g.integers(0,1<<(width*8),10000,dtype=dt);b=g.integers(0,1<<(width*8),10000,dtype=dt)
        a[:4]=[0,1<<(width*8-1),(1<<(width*8))-1,(1<<(width*8-1))-1]
        assert restore_ordered(ordered_residual(a.tobytes(),b.tobytes(),width),b.tobytes(),width)==a.tobytes()

def test_actual_native_torch_storage_dtype_attestation(tmp_path):
    p=tmp_path/"a.pt";x={"fp32":torch.randn(100,dtype=torch.float32),"fp16":torch.randn(50,dtype=torch.float16),"int":torch.arange(20)}
    torch.save(x,p);sha=hashlib.sha256(p.read_bytes()).hexdigest()
    a=attest_typed_storages(x,p,trusted_sha256=sha,disposable=True)
    assert sorted(a.members.values())==[2,4]

def test_typed_stream_candidate_exact_and_nonworse(tmp_path):
    from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta
    b=tmp_path/"base.pt";t=tmp_path/"target.pt";g=torch.Generator().manual_seed(7)
    a={"w":torch.randn(65536,generator=g),"h":torch.randn(65536,generator=g).half()}
    z={"w":a["w"]+.0001,"h":(a["h"]+.001).half()}
    torch.save(a,b);torch.save(z,t)
    ba=attest_typed_storages(a,b,trusted_sha256=hashlib.sha256(b.read_bytes()).hexdigest(),disposable=True)
    ta=attest_typed_storages(z,t,trusted_sha256=hashlib.sha256(t.read_bytes()).hexdigest(),disposable=True)
    old=create_stream_delta(b,t,tmp_path/"old",chunk_size=65536,adjacent_refs=True)
    new=create_stream_delta(b,t,tmp_path/"new",chunk_size=65536,adjacent_refs=True,reference_attestation=ba,target_attestation=ta)
    assert new["archive_bytes"]<=old["archive_bytes"]
    for s,path in [(old,"old"),(new,"new")]:
        r=tmp_path/("restore-"+path)
        reconstruct_stream_delta(b,tmp_path/path,r,trusted_base_sha256=s["base_sha256"],trusted_target_sha256=s["target_sha256"],trusted_delta_sha256=s["archive_sha256"])
        assert r.read_bytes()==t.read_bytes()
