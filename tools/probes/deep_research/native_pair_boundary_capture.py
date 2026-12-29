"""Research V658: observe actual wave pair boundaries, do not split training.

The native wave increments total_pairs_trained before its first stimulus
vector call. A scoped class-method observation matches that counter and
exact stimulus IDs, saves immutable runtime snapshot bytes for later
read-only inspection, then calls the unmodified method. Never substitute
an input, update a weight, or resume a suspended Python training stack.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import os
import torch
from ziwago.organism.trainer_handoff import data_sha256

@contextmanager
def observe_pair_boundaries(core,pairs,directory,*,max_bytes=4*1024**3):
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    if type(max_bytes) is not int or max_bytes<1 or not 1<=len(pairs)<=32:raise ValueError("invalid bounded pair snapshot inventory")
    expected=[tuple(p.stimulus_ids) for p in pairs]
    first=int(core.total_pairs_trained)
    cls=type(core);original=cls.compute_stimulus_vec64;rows=[];captured=set();used=0
    def observer(owner,ids,*args,**kwargs):
        nonlocal used
        if owner is core:
            n=int(owner.total_pairs_trained)-first
            if 1<=n<=len(expected) and n not in captured and tuple(ids)==expected[n-1]:
                if n!=len(rows)+1:raise RuntimeError("actual pair boundary order drift")
                snapshot=owner.export_runtime_state();pin=data_sha256(snapshot)
                p=root/f"prefix-{n-1:02d}.pt"
                if p.exists():raise RuntimeError("duplicate prefix snapshot path")
                torch.save(snapshot,p);os.chmod(p,0o600);used+=p.stat().st_size
                if used>max_bytes:raise RuntimeError("bounded prefix snapshot bytes exceeded")
                if data_sha256(owner.export_runtime_state(reuse_tensors=True,versions={}))!=pin:
                    raise RuntimeError("snapshot observation mutated owner")
                rows.append(dict(prefix=n-1,pair_index=n-1,stimulus_ids=list(ids),snapshot_sha=pin,file=str(p),bytes=p.stat().st_size,
                    total_pairs_trained=int(owner.total_pairs_trained)))
                captured.add(n)
        return original(owner,ids,*args,**kwargs)
    cls.compute_stimulus_vec64=observer
    try:
        yield rows
        if captured!=set(range(1,len(expected)+1)):raise RuntimeError("incomplete actual wave boundary capture")
    finally:cls.compute_stimulus_vec64=original

def load_boundary(row):
    x=torch.load(row["file"],map_location="cpu",weights_only=True)
    if data_sha256(x)!=row["snapshot_sha"]:raise RuntimeError("prefix archive digest mismatch")
    return x
