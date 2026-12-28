"""Research-only label-free focus at the actual native selected CA3 pole.

V33 full-prompt raw transmit was causally silent at decoder coordinates.
Here observe original native clause pole selection, then transform only
the returned SINGLE pole for the exact prompt before existing Mesh
preparation. Never alters selection/retrieval IDs, weights, registered
vocabulary, actual generation decisions or hooks outside disposable eval.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
from ziwago.organism.trainer_handoff import data_sha256
from .anchor_focus import focused_input


@contextmanager
def observe_pole_focus(core,prompt,mode):
    if mode not in ("native","focus","angle_sham"):raise ValueError("invalid research arm")
    ids=tuple(core.encode_text(prompt));name="compute_clause_attractor_poles";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);receipts=[]
    @wraps(native)
    def wrapped(text,*args,**kwargs):
        poles=native(text,*args,**kwargs)
        if text!=prompt:return poles
        if int(getattr(core,"_evaluation_depth",0))<1:raise ValueError("pole focus requires disposable evaluation")
        if not isinstance(poles,list) or len(poles)!=1:
            receipts.append(dict(mode=mode,status="abstain_multiple_or_missing_poles",pole_count=len(poles)))
            return poles
        p=poles[0];changed,report=focused_input(core,p,ids,mode)
        receipts.append(dict(mode=mode,**report,pole_count=1,native_pole_sha256=data_sha256(p),sent_pole_sha256=data_sha256(changed),
                             actual_selected_ca3_ids=list(core.last_selected_ca3_pole_indices),release_permitted=False))
        return [changed]
    setattr(core,name,wrapped)
    try:yield receipts
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
