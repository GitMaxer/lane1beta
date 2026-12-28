"""Research-only physical positional sensory pulse with fixed angular budget.

No final query, IDs, logits, tokenizer, or native decoder changes. The
bag baseline canonicalizes by actual token ID. Forward and reversed
position controls use the same fixed signed permutations.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256

def position_pole(q,ids,vectors,mode,cosine=.95):
    if (mode not in ("bag","forward","reverse") or q.ndim!=1 or vectors.ndim!=2 or len(ids)!=len(vectors) or not len(ids)
        or vectors.shape[1]!=len(q) or not 0<cosine<1 or not bool(torch.isfinite(q).all()) or not bool(torch.isfinite(vectors).all()) or not q.norm() or not (vectors.norm(dim=1)>0).all()):raise ValueError("invalid bounded position input")
    x=torch.nn.functional.normalize(vectors,dim=1)
    if mode=="bag":v=x[sorted(range(len(ids)),key=lambda i:ids[i])].sum(0)
    else:
        acc=[]
        for i,row in enumerate(x):
            p=i if mode=="forward" else len(x)-1-i
            g=torch.Generator(device="cpu").manual_seed(8291+p)
            perm=torch.randperm(len(q),generator=g).to(q.device)
            sign=(torch.randint(0,2,(len(q),),generator=g)*2-1).to(q)
            acc.append(row[perm]*sign)
        v=torch.stack(acc).sum(0)
    u=torch.nn.functional.normalize(q,dim=0);ortho=v-u*(u@v)
    if float(ortho.norm())<1e-8:raise ValueError("degenerate angular pulse")
    pole=(cosine*u+math.sqrt(1-cosine*cosine)*torch.nn.functional.normalize(ortho,dim=0))*q.norm()
    return pole

@contextmanager
def observe_position_prepare(core,prompt,arm):
    if arm not in ("native","bag","forward","reverse"):raise ValueError("invalid position arm")
    ids=tuple(core.encode_text(prompt));name="_prepare_language_sequence";original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def watch(q,clause_poles=None,**kw):
        if not int(getattr(core,"_evaluation_depth",0)):raise ValueError("disposable native evaluation only")
        selected=[q] if clause_poles is None else list(clause_poles)
        if len(selected)!=1 or not torch.equal(selected[0],q):raise ValueError("single native pole required")
        p=position_pole(q,ids,torch.stack([core.get_vec64(int(i)).to(q) for i in ids]),"bag" if arm=="native" else arm)
        seq=[q] if arm=="native" else [q,p,q]
        start=core.chemistry.tick;out=original(q,seq,**kw);elapsed=core.chemistry.tick-start
        c=float(torch.nn.functional.cosine_similarity(q,p,dim=0))
        if abs(c-.95)>1e-5 or elapsed<len(seq)+1:raise RuntimeError("position pulse angle or physical debit mismatch")
        rows.append(dict(arm=arm,prompt_ids=list(ids),native_q_sha256=data_sha256(q),pulse_sha256=data_sha256(p),cosine=c,sent_poles=[data_sha256(v) for v in seq],
            actual_prep_ticks=elapsed,actual_selected_ca3_ids=list(core.last_selected_ca3_pole_indices),release_permitted=False))
        return out
    setattr(core,name,watch)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
