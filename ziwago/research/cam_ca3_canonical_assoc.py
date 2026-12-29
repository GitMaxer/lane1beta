"""Detached TRAIN-only association of actual CA3 variants to observed canonical codes.

No production hook. The explicit disposable trial uses native auto-writer
receipts and updates the existing association matrix after a physical step.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import torch

MODES=("native","bipolar","continuous","centered","self_continuous","wrong_continuous")


def observed_cue(owner,input_):
    from .cam_ca3_auto_writer import _SCOPE
    from ziwago.organism.trainer_handoff import data_sha256
    outer=_SCOPE.get()
    if (outer is None or outer["owner"] is not owner or outer["policy"].mode!="native"
        or outer["pending"] is not None or not outer["rows"] or owner._ach!=.8
        or owner.adenosine!=0. or owner.last_encode_gain!=1.
        or input_.dtype!=torch.float32 or input_.device.type!="cpu" or input_.ndim!=1
        or input_.numel()!=owner.cfg.n_ec):
        raise ValueError("Completed actual native TRAIN observation required")
    r=outer["rows"][-1]
    if (r["tick"]!=owner.tick_n or owner.n_stored!=r["before_count"]+1
        or data_sha256(input_)!=r["input_sha256"] or data_sha256(owner.w_ca3)!=r["after_auto_sha256"]
        or data_sha256(owner.w_ca3_assoc)!=r["pre_assoc_sha256"]):
        raise ValueError("Actual native writer/input/association ownership mismatch")
    ec=owner.encode_ec(input_[None,:],ach=.8)
    gate=.5*(1.+owner.theta_osc())*(.5+.5*.8)
    dg=owner.dg_code(ec*(.6+.4*gate),track_usage=False)
    ach_gain=float(torch.clamp(torch.tensor(.8),0.,1.))
    raw=(torch.relu(owner.dg_to_ca3_sparse(dg))*(.5+.5*ach_gain)).flatten()
    if (not bool(torch.isfinite(raw).all()) or not owner._has_informative_ca3_pattern(raw)
        or data_sha256(owner._binarize(raw))!=r["code_sha256"]):
        raise RuntimeError("Physical source code does not match reconstructed actual cue")
    return dict(tick=r["tick"],input_sha256=r["input_sha256"],writer_code=r["writer_code"],
                code_sha256=r["code_sha256"],raw=raw.tolist(),raw_sha256=data_sha256(raw),dg_sha256=data_sha256(dg))


def build_plan(rows,families,start,stop):
    """Fixed TRAIN manifest; globally conflicting source or target codes abstain."""
    if (type(rows) is not tuple or type(families) is not tuple or not 1<=len(rows)<=128
        or len(rows)!=len(families) or type(start) is not int or type(stop) is not int
        or not 2<=start<stop<=len(rows) or tuple(families[:start])!=tuple(range(start))
        or any(type(i) is not int or i<0 for i in families)):
        raise ValueError("Bounded physical training-only family plan required")
    from ziwago.organism.trainer_handoff import data_sha256
    by={};canonical={}
    for t,(r,family) in enumerate(zip(rows,families,strict=True)):
        if r["tick"]!=t+1 or type(r["writer_code"]) is not list:
            raise ValueError("Actual chronological writer receipt required")
        code=torch.tensor(r["writer_code"],dtype=torch.float32)
        raw=torch.tensor(r["raw"],dtype=torch.float32)
        if (code.ndim!=1 or not 8<=code.numel()<=2048 or code.shape!=raw.shape
            or not bool(((code==1)|(code==-1)).all() and torch.isfinite(raw).all())
            or data_sha256(code)!=r["code_sha256"] or data_sha256(raw)!=r["raw_sha256"]):
            raise ValueError("Invalid observed native source witness")
        by.setdefault(r["code_sha256"],set()).add(family)
        if t<start:canonical[family]=r["code_sha256"]
    targets={k for k in canonical if len(by[canonical[k]])==1}
    candidates=sorted(set(families[start:stop])&targets)
    wrong={k:candidates[(j+1)%len(candidates)] for j,k in enumerate(candidates)} if len(candidates)>=2 else {}
    entries=[]
    for t,(r,family) in enumerate(zip(rows,families,strict=True)):
        reason="outside_curriculum"
        if start<=t<stop:
            reason=("unknown_target" if family not in canonical else
                    "conflicting_canonical" if family not in targets else
                    "conflicting_source" if len(by[r["code_sha256"]])!=1 else
                    "no_distinct_control" if family not in wrong else "paired")
        entries.append(dict(tick=t+1,family=family,input_sha256=r["input_sha256"],
            code_sha256=r["code_sha256"],raw_sha256=r["raw_sha256"],reason=reason,
            canonical_index=family if reason=="paired" else None,
            wrong_index=wrong[family] if reason=="paired" else None))
    return dict(rows=rows,entries=tuple(entries),start=start,stop=stop,
                families=families,format="cam.ca3.canonical-train.v1")


def association_delta(raw,code,target,mode):
    if (mode not in MODES[1:] or any(type(v) is not torch.Tensor or v.device.type!="cpu"
        or v.dtype!=torch.float32 or v.ndim!=1 or v.shape!=raw.shape for v in (raw,code,target))
        or not bool(torch.isfinite(raw).all() and ((code==1)|(code==-1)).all()
                    and ((target==1)|(target==-1)).all())):
        raise ValueError("Finite actual cue/target required")
    n=raw.numel()
    q=code if mode=="bipolar" else (raw-raw.mean() if mode=="centered" else raw)
    if mode!="bipolar":
        norm=float(q.double().norm())
        if norm<=1e-12 or not math.isfinite(norm):raise ValueError("Degenerate actual cue")
        q=q*(math.sqrt(n)/norm)
    delta=torch.outer(target,q)/n
    delta.fill_diagonal_(0.)
    return delta


@contextmanager
def canonical_trial(owner,*,plan,expected_sha256,mode,disposable=False):
    from .cam_ca3_auto_writer import _SCOPE
    from .cam_ca3_dose import _SCOPE as dose
    from .cam_ca3_subspace import _SCOPE as subspace
    from .cam_ca3_information import _SCOPE as info
    from ziwago.organism.trainer_handoff import data_sha256
    outer=_SCOPE.get()
    if (disposable is not True or mode not in MODES or outer is None or outer["owner"] is not owner
        or outer["policy"].mode!="native" or outer["rows"] or owner.tick_n!=0 or owner.n_stored!=0
        or not bool((owner.w_ca3_assoc==0).all()) or any(x.get() is not None for x in (dose,subspace,info))
        or data_sha256(plan)!=expected_sha256 or plan!=build_plan(plan["rows"],plan["families"],plan["start"],plan["stop"])
        or tuple(r["input_sha256"] for r in plan["entries"])!=outer["schedule"]):
        raise ValueError("Exact pinned disposable physical canonical manifest required")
    receipts=[]
    def observe(input_):
        if any(x.get() is not None for x in (dose,subspace,info)):
            raise ValueError("No stacked writers")
        if data_sha256(plan)!=expected_sha256:raise ValueError("Stale training manifest")
        t=len(receipts)
        if t>=len(plan["entries"]) or len(outer["rows"])!=t+1:
            raise ValueError("Exactly one association receipt per physical TRAIN tick")
        actual=observed_cue(owner,input_)
        entry=plan["entries"][t]
        if any(actual[k]!=entry[k] for k in ("tick","input_sha256","code_sha256","raw_sha256")):
            raise ValueError("Actual TRAIN observation differs from pinned manifest")
        W=owner.w_ca3_assoc
        before=data_sha256(W)
        result=dict(**entry,mode=mode,pre_assoc_sha256=before,delta_sha256=None,target_code_sha256=None,
                    delta_norm=0.,post_assoc_sha256=before)
        if entry["reason"]=="paired" and mode!="native":
            raw=torch.tensor(actual["raw"],dtype=torch.float32)
            code=torch.tensor(actual["writer_code"],dtype=torch.float32)
            target_index=entry["wrong_index"] if mode=="wrong_continuous" else entry["canonical_index"]
            target=code if mode=="self_continuous" else torch.tensor(plan["rows"][target_index]["writer_code"],dtype=torch.float32)
            delta=association_delta(raw,code,target,mode)
            W.copy_((W+delta).clamp(-1.,1.))
            result.update(delta_sha256=data_sha256(delta),target_code_sha256=data_sha256(target),
                          delta_norm=float(delta.norm()),post_assoc_sha256=data_sha256(W))
        receipts.append(result)
    yield observe,receipts
    if len(receipts)!=len(outer["schedule"]):
        raise RuntimeError("Incomplete disposable physical canonical trial")
