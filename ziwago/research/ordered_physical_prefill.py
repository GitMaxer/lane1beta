"""Research-only prompt chunk trajectory over the existing native preparation.

The final decoder query, actual CA3 IDs, vocabulary, scores and production
decoder are untouched. Extra physical owner ticks are paid in all candidate
arms; the reversed control shares the exact same chunk vectors.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import torch
from ziwago.organism.trainer_handoff import data_sha256

def chunk_poles(native,vectors,parts=4,mix=.35):
    if (native.ndim!=1 or vectors.ndim!=2 or native.shape[0]!=vectors.shape[1] or type(parts) is not int
            or not 1<=parts<=len(vectors) or not 0<mix<=1 or not bool(torch.isfinite(vectors).all()) or not bool(torch.isfinite(native).all())
            or not bool(native.norm()) or not bool((vectors.norm(dim=1)>0).all())):raise ValueError("invalid causal chunk inventory")
    base=torch.nn.functional.normalize(native,dim=0);poles=[]
    for group in torch.tensor_split(torch.nn.functional.normalize(vectors,dim=1),parts):
        v=group.sum(0)
        if not bool(v.norm()):raise ValueError("degenerate chunk vector")
        p=torch.nn.functional.normalize(base+mix*torch.nn.functional.normalize(v,dim=0),dim=0)*native.norm()
        poles.append(p)
    return tuple(poles)

@contextmanager
def observe_chunk_prepare(core,prompt,arm):
    if arm not in ("native","repeated","ordered","reversed"):raise ValueError("invalid physical trajectory arm")
    ids=tuple(core.encode_text(prompt));name="_prepare_language_sequence";original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def watch(q,clause_poles=None,**kw):
        if not int(getattr(core,"_evaluation_depth",0)):raise ValueError("disposable native evaluation only")
        selected=[q] if clause_poles is None else list(clause_poles)
        if len(selected)!=1 or not torch.equal(selected[0],q):raise ValueError("single native pole required")
        p=chunk_poles(q,torch.stack([core.get_vec64(int(i)).to(q) for i in ids]))
        seq=[q] if arm=="native" else [q,*(tuple(q for _ in p) if arm=="repeated" else p if arm=="ordered" else p[::-1]),q]
        start=core.chemistry.tick;out=original(q,seq,**kw);elapsed=core.chemistry.tick-start
        rows.append(dict(arm=arm,prompt_ids=list(ids),native_q_sha256=data_sha256(q),chunk_hashes=[data_sha256(v) for v in p],sent_poles=[data_sha256(v) for v in seq],
            actual_prep_ticks=elapsed,expected_min_ticks=len(seq)+1,actual_selected_ca3_ids=list(core.last_selected_ca3_pole_indices),release_permitted=False))
        if elapsed<len(seq)+1:raise RuntimeError("native physical preparation tick debit missing")
        return out
    setattr(core,name,watch)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
