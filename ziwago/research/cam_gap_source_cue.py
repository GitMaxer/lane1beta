"""Attested actual raw source to native CA3 prediction; explicit no-link abstention."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_READ=ContextVar("cam_gap_source_read",default=None)

def _matrix_sha(owner):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([owner.w_ca3,owner.w_ca3_seq,owner.w_ca3_assoc,owner.n_stored])

class GapSourceCapture:
    """One-use destination for actual event records, populated only on completed native trial."""
    def __init__(self):
        self._owner=None
        self._entries=None
        self._source=None
        self._matrix=None
        self._manifest=None
    @property
    def manifest_sha256(self):
        if self._manifest is None:raise ValueError("No complete native source capture")
        return self._manifest

def seal_gap_capture(capture,owner,source,entries,rows):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(capture) is not GapSourceCapture or capture._entries is not None or not 1<=len(entries)<=64:
        raise ValueError("Fresh bounded actual source capture required")
    by={e["tick"]:e for e in entries}
    if len(by)!=len(entries):raise RuntimeError("Duplicate physical writer")
    outgoing=set()
    for r in rows:
        if not r["sequence_write"]:continue
        src=r["source"];e=by[src["tick"]]
        if (e["trajectory"]!=src["trajectory"] or e["ordinal"]!=src["ordinal"]
            or e["input_sha256"]!=src["input_sha256"] or e["code_sha256"]!=src["code_sha256"]):
            raise RuntimeError("Native source writer evidence mismatch")
        if src["trajectory"]==r["trajectory"] and src["ordinal"]==r["ordinal"]-1:outgoing.add(src["tick"])
    bank=[]
    for e in entries:
        if data_sha256(e["input"])!=e["input_sha256"] or data_sha256(e["code"])!=e["code_sha256"]:
            raise RuntimeError("Native source capture tensor identity")
        bank.append({**e,"outgoing":e["tick"] in outgoing})
    capture._owner=owner;capture._entries=tuple(bank);capture._source=source;capture._matrix=_matrix_sha(owner)
    capture._manifest=data_sha256([source,capture._matrix,capture._entries])

@dataclass(frozen=True)
class GapCuePolicy:
    threshold:float=.75
    margin:float=.2
    fraction:float=.5
    def __post_init__(self):
        if (type(self.threshold) not in (int,float) or not math.isfinite(self.threshold) or not 0<=self.threshold<=1
            or type(self.margin) not in (int,float) or not math.isfinite(self.margin) or not 0<=self.margin<=2
            or type(self.fraction) not in (int,float) or not math.isfinite(self.fraction) or not .1<=self.fraction<=.9):
            raise ValueError("Bounded native source cue thresholds")

def _validate(owner,capture,source,pin):
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    if (type(capture) is not GapSourceCapture or capture._owner is not owner or capture._entries is None
        or source!=capture._source or source!=runtime_source_sha256() or capture._matrix!=_matrix_sha(owner)
        or pin!=capture._manifest or data_sha256([source,capture._matrix,capture._entries])!=pin):
        raise ValueError("Exact actual source capture owner/source pin required")

@contextmanager
def gap_cue_trial(owner,*,capture,policy,source_sha256,manifest_sha256,disposable=False):
    from ziwago.memory.hippocampus import Hippocampus
    from .cam_sensory_anchor import _unstacked
    from .cam_ca3_gap import _SCOPE
    from .cam_certified_anchor import CertifiedAnchorIndex
    if (type(owner) is not Hippocampus or type(policy) is not GapCuePolicy or disposable is not True
        or _READ.get() is not None or _SCOPE.get() is not None or not _unstacked()):
        raise ValueError("Explicit unstacked native gap source read required")
    _validate(owner,capture,source_sha256,manifest_sha256)
    by={e["tick"]:e for e in capture._entries}
    index=CertifiedAnchorIndex({i:e["input"] for i,e in by.items()},fraction=policy.fraction)
    rows=[];s=dict(owner=owner,capture=capture,source=source_sha256,pin=manifest_sha256,policy=policy,by=by,index=index,rows=rows)
    token=_READ.set(s)
    try:yield rows
    finally:
        _READ.reset(token)
        _validate(owner,capture,source_sha256,manifest_sha256)

def actual_gap_cue_predict(owner,query,*,ach=.8,adenosine=0.):
    """One actual native read; two native predictions on native vs witnessed SOURCE codes."""
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_sensory_anchor import _unstacked
    from .cam_ca3_gap import _SCOPE
    s=_READ.get()
    if s is None or s["owner"] is not owner or not _unstacked() or _SCOPE.get() is not None or len(s["rows"])>=256:
        raise ValueError("Bounded native source read scope required")
    _validate(owner,s["capture"],s["source"],s["pin"])
    if (type(query) is not torch.Tensor or query.device.type!="cpu" or query.dtype!=torch.float32
        or tuple(query.shape)!=(owner.cfg.n_ec,) or not bool(torch.isfinite(query).all()) or not bool(query.double().norm()>0)):
        raise ValueError("Actual finite raw query required")
    start=owner.tick_n;count=owner.n_stored
    out=owner.step(query,ach=ach,adenosine=adenosine,learn=False)
    if owner.tick_n!=start+1 or owner.n_stored!=count:raise RuntimeError("Actual native physical read mismatch")
    _validate(owner,s["capture"],s["source"],s["pin"])
    native_cue=(owner._binarize(out.ca3)>0).float().flatten()
    ordinary=owner.ca3_predict_next(native_cue).flatten()
    policy=s["policy"];chosen,certificate=s["index"].search(query,threshold=policy.threshold,margin=policy.margin)
    p=dict(tick=owner.tick_n,input_sha256=data_sha256(query),native_ca3_sha256=data_sha256(out.ca3),
        native_cue=native_cue.int().tolist(),native_prediction=ordinary.int().tolist(),
        chosen_tick=chosen,reason="no_certified_source",source=None,predicted_bits=None,certificate=certificate)
    if chosen is not None:
        e=s["by"][chosen]
        p["source"]={k:e[k] for k in ("trajectory","ordinal","tick","input_sha256","code_sha256","outgoing")}
        if not e["outgoing"]:p["reason"]="no_attested_outgoing_link"
        else:
            p["reason"]="attested_source_code"
            p["predicted_bits"]=owner.ca3_predict_next(e["code"]).flatten().int().tolist()
    s["rows"].append(p)
    return p
