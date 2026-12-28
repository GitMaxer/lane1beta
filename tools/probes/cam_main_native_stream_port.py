"""Read-only original main runtime + isolated standalone exact streaming codec."""
import hashlib,json,tempfile
from pathlib import Path
import torch
from test_night02_mesh_recovery_exposure import native_fixture
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta

c=native_fixture();initial=c.export_runtime_state();origin=data_sha256(initial)
start=int(c.chemistry.tick)
with tempfile.TemporaryDirectory(prefix="cam_detached_main_codec_") as d:
    p=Path(d);b=p/"base.pt";t=p/"target.pt";a=p/"stream";r=p/"restored.pt"
    torch.save(initial,b)
    for i in range(4):c.life.present(c,torch.ones(64)*(.05+i*.02),plastic_override=False,hippocampal_learning_override=False)
    assert int(c.chemistry.tick)>start
    target=c.export_runtime_state();finger=data_sha256(target)
    assert finger!=origin
    torch.save(target,t)
    stats=create_stream_delta(b,t,a,chunk_size=65536,adjacent_refs=True)
    reconstruct_stream_delta(b,a,r,trusted_base_sha256=stats["base_sha256"],trusted_target_sha256=stats["target_sha256"],trusted_delta_sha256=stats["archive_sha256"])
    assert hashlib.sha256(r.read_bytes()).digest()==hashlib.sha256(t.read_bytes()).digest()
    restored=torch.load(r,map_location="cpu",weights_only=False)
    assert data_sha256(restored)==finger
    c.load_runtime_state(initial,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==origin
    c.load_runtime_state(restored,remove_missing_attributes=True)
    assert data_sha256(c.export_runtime_state())==finger
    print(json.dumps(dict(status="MAIN_NATIVE_EXACT_STREAM_ROUNDTRIP",base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,delta_bytes=a.stat().st_size,
              physical_ticks=int(c.chemistry.tick)-start,base_sha256=stats["base_sha256"],target_sha256=stats["target_sha256"],archive_sha256=stats["archive_sha256"],
              native_state_sha256=finger,exact_restored=True),indent=2))
