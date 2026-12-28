"""Research-only prompt-grounded local query anchor at native sensory transmit.

No output token labels, color/answer inventory or logits enter this
intervention. A unique repeated BPE content token connects context
and final question, and a symmetric neighborhood is added to the
native analog vector before its ORIGINAL single physical transmit.
No default source patch, no new decoder or state reuse.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import torch
from torch.nn.functional import normalize
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import select_prep_pole

STOP=frozenset("the and that this those these what which where when how name describe describes color colour is are was were of for with from beside rests look near next to on in at a an".split())


def anchor_from_tokens(ids,decode):
    """Unique exact BPE anchor across context/final sentence; otherwise abstain."""
    if type(ids) not in (tuple,list) or any(type(t) is not int or t<0 for t in ids):
        raise ValueError("invalid input IDs")
    tokens=[decode(t).strip().lower() for t in ids]
    separators=[i for i,t in enumerate(tokens) if t in (".","!",";") and i<len(ids)-1]
    if not separators:return None
    sep=separators[-1];left=Counter(ids[:sep]);right=Counter(ids[sep+1:])
    candidates=[]
    for i,tid in enumerate(ids[:sep]):
        word=tokens[i]
        if len(word)>=3 and word.isalpha() and word not in STOP and left[tid]==1 and right[tid]==1:
            candidates.append(i)
    if len(candidates)!=1:return None
    i=candidates[0]
    # symmetric nearest neighbors, not a directional preceding-word extractor.
    positions=tuple(j for j in (i-1,i,i+1) if 0<=j<sep)
    if len(positions)<2:return None
    return dict(anchor=i,positions=positions,context_end=sep)


def focused_input(core,raw,ids,mode,*,strength=1.):
    if (mode not in ("native","focus","angle_sham") or type(strength) not in (int,float)
            or not 0<=strength<=2 or not isinstance(raw,torch.Tensor) or raw.shape!=(64,)
            or not torch.isfinite(raw).all() or not raw.norm()):
        raise ValueError("invalid finite native sensory input")
    anchor=anchor_from_tokens(ids,core.decode_token)
    if anchor is None:return raw,dict(status="abstain_no_unique_anchor",anchor=None)
    if mode=="native":
        return raw,dict(status="native_control",anchor=anchor)
    vectors=torch.stack([core.get_vec64(ids[j]).to(raw) for j in anchor["positions"]])
    if not torch.isfinite(vectors).all():raise ValueError("nonfinite native input vector")
    weights=torch.tensor([1. if j==anchor["anchor"] else .5 for j in anchor["positions"]],device=raw.device,dtype=raw.dtype)
    focus=(vectors*weights[:,None]).sum(0)
    if not focus.norm():return raw,dict(status="abstain_degenerate_focus",anchor=anchor)
    candidate=normalize(normalize(raw,dim=0)+strength*normalize(focus,dim=0),dim=0)
    if mode=="angle_sham":candidate=select_prep_pole(raw,candidate,"angle_control",lambda v,k:v.roll(k,0))
    return candidate,dict(status="applied",anchor=anchor,cosine_to_native=float(torch.dot(normalize(raw,dim=0),normalize(candidate,dim=0))))


@contextmanager
def observe_anchor_focus(core,prompt,mode):
    """Attach the pre-transmit intervention on exact full-prompt calls only.

    Native analog computation and its original transmit are executed once.
    Clause/subsequence calls, unrelated stimulus and decoder remain stock.
    Temporary wrapper is removed on success/failure and cannot be invoked
    during non-evaluation; no permanent owner hook is installed.
    """
    if mode not in ("native","focus","angle_sham"):raise ValueError("invalid diagnostic arm")
    ids=tuple(core.encode_text(prompt));name="compute_stimulus_vec64";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);receipts=[]
    @wraps(native)
    def wrapped(given,*args,**kwargs):
        if tuple(given)!=ids:return native(given,*args,**kwargs)
        if int(getattr(core,"_evaluation_depth",0))<1:raise ValueError("anchor focus requires disposable evaluation")
        tx_name="_transmit_temporal_vector";tx=getattr(core,tx_name);tx_had=tx_name in vars(core);tx_prior=vars(core).get(tx_name)
        local=[]
        @wraps(tx)
        def shifted(raw,*aa,**kk):
            changed,receipt=focused_input(core,raw,ids,mode)
            local.append(dict(mode=mode,**receipt,native_sha256=data_sha256(raw),sent_sha256=data_sha256(changed),
                              input_dimension=len(raw),native_call=True))
            return tx(changed,*aa,**kk)
        setattr(core,tx_name,shifted)
        try:
            result=native(given,*args,**kwargs)
            if len(local)!=1:raise RuntimeError("expected one actual native sensory transmit")
            receipts.extend(local)
            return result
        finally:
            if tx_had:setattr(core,tx_name,tx_prior)
            elif tx_name in vars(core):delattr(core,tx_name)
    setattr(core,name,wrapped)
    try:yield receipts
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
