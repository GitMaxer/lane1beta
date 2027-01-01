"""Local persisted owner checkpoint for strict *within-run* CAL qualification.
The artifact is self-produced and never a cross-owner substitute. File IO
is not an experimental physical tick; exact data tree hash required before
and after serialization and restore. Keep checkpoint local, publish receipt.
"""
from pathlib import Path
from hashlib import sha256
import os
import torch
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256

def file_pin(path):
    h=sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()

def persist_current_owner(core,path):
    path=Path(path);req(not path.exists(),'refusing to overwrite owner checkpoint');path.parent.mkdir(parents=True,exist_ok=True)
    owner=core.export_runtime_state();pin=data_sha256(owner);temp=path.with_suffix(path.suffix+'.tmp')
    req(not temp.exists(),'existing checkpoint temporary file')
    try:
        torch.save(owner,temp)
        with temp.open('rb') as f:os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp.exists():temp.unlink()
    digest=file_pin(path);n=path.stat().st_size
    # Own locally created data-only snapshot only; no external pickle is loaded.
    del owner
    loaded=torch.load(path,map_location='cpu',weights_only=False)
    req(data_sha256(loaded)==pin and file_pin(path)==digest,'serialized checkpoint tree/file mismatch')
    req(data_sha256(core.export_runtime_state())==pin,'owner changed before local reload')
    core.load_runtime_state(loaded,remove_missing_attributes=True,_transactional=False)
    del loaded
    req(data_sha256(core.export_runtime_state())==pin,'exact persisted owner restore mismatch')
    return dict(owner_pin=pin,file_sha256=digest,file_bytes=n,serialized_exact=True,restored_exact=True,scope='same_run_local_self_produced_checkpoint')
