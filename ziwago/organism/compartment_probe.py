"""Wave67 passive observer of the actual feed-forward drive seam.

The context is external to runtime snapshots. It observes a borrowed effective
matrix only when the native drive materialized one. No second drive, fake
activation, weight substitution or target is involved.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_SCOPE=ContextVar("wave67_compartment_drive",default=None)


class _DriveScope:
    def __init__(self,core,journal,max_rows):
        self.core=core
        self.max_rows=max_rows
        self.rows=[]
        self.by_syn={}
        for cid,s in journal.columns.items():
            syn=journal._syn(cid)
            indices=s["seen"].nonzero(as_tuple=True)
            self.by_syn[id(syn)]=(cid,syn,indices,s["origin"][indices].clone())
        self.columns=sorted(cid for cid,_,_,_ in self.by_syn.values())


@contextmanager
def compartment_probe(core,journal,*,max_rows=4096):
    from ..scco.compartment_journal import CompartmentReplayJournal
    if (_SCOPE.get() is not None or not isinstance(journal,CompartmentReplayJournal)
            or journal.core is not core or getattr(core,"_evaluation_depth",0)<=0
            or core.learning_enabled or core.life.learning_enabled
            or type(max_rows) is not int or not 1<=max_rows<=65536):
        raise RuntimeError("Wave67 requires an exclusive read-only owner-bound drive observer")
    scope=_DriveScope(core,journal,max_rows)
    token=_SCOPE.set(scope)
    try:yield scope
    finally:_SCOPE.reset(token)


def current_compartment_probe():
    return _SCOPE.get()


def observe_ff_drive(syn,x,gate,drive,ampa):
    scope=_SCOPE.get()
    if scope is None:return
    entry=scope.by_syn.get(id(syn))
    if entry is None:return
    import torch
    from ..core.synapse import SPARSE_INPUT_THRESHOLD
    from .trainer_handoff import data_sha256
    if (entry[1] is not syn or getattr(scope.core,"_evaluation_depth",0)<=0
            or scope.core.learning_enabled or scope.core.life.learning_enabled):
        raise RuntimeError("Wave67 drive observer escaped the read-only owner")
    if len(scope.rows)>=scope.max_rows:
        raise TimeoutError("Wave67 drive receipt budget exhausted")
    cid,_,(ri,ci),origin=entry
    with torch.no_grad():
        x2=x.detach().reshape(-1,syn.n_pre)
        bsz=x2.shape[0]
        if gate is None:
            pre=x2.abs()>SPARSE_INPUT_THRESHOLD
            post=torch.ones((bsz,syn.n_post),dtype=torch.bool,device=x.device)
        else:
            pre,post=gate
            if (pre.shape!=(bsz,syn.n_pre) or post.shape!=(bsz,syn.n_post)
                    or pre.dtype!=torch.bool or post.dtype!=torch.bool):
                raise RuntimeError("Wave67 lacks drive-time transmission gates")
        structural=syn.mask[ri,ci]
        selected_gate=pre[:,ci]&post[:,ri]&structural.unsqueeze(0)
        counts={"tracked_contacts":int(ri.numel()),"structural_contacts":int(structural.sum()),
                "pre_active_contact_samples":int((pre[:,ci]&structural.unsqueeze(0)).sum()),
                "open_contact_samples":int(selected_gate.sum())}
        # PDSR skips building the buffer when it projects no active
        # input or no open output. Do not borrow a stale buffer in that case.
        materialized=gate is None or bool(pre.any() and post.any())
        if materialized:
            weight=syn.borrow_drive_weight()[ri,ci].clone()
            terms=torch.where(selected_gate,x2[:,ci]*weight.unsqueeze(0),0.)
            effective={"available":True,"sha256":data_sha256(weight),
                "l1":float(weight.double().abs().sum()),"nonzero_contacts":int(weight.count_nonzero())}
        else:
            if bool(drive.count_nonzero()):
                raise RuntimeError("Silent native gate emitted nonzero FF drive")
            terms=torch.zeros_like(selected_gate,dtype=x2.dtype)
            effective={"available":False,"reason":"native_projection_skipped"}
        # Sum observed contact-local terms separately, not a reconstruction of
        # the entire native GEMM or attribution to later recurrent spikes.
        projected=terms.new_zeros((bsz,syn.n_post),dtype=torch.float64)
        projected.index_add_(1,ri,terms.double())
        by_origin=[]
        for bits in sorted(set(origin.detach().cpu().tolist())):
            sel=origin==bits
            by_origin.append({"bits":int(bits),"contacts":int(sel.sum()),
                "open_contact_samples":int(selected_gate[:,sel].sum()),
                "nonzero_terms":int(terms[:,sel].count_nonzero()),
                "term_l1":float(terms[:,sel].double().abs().sum()),
                "signed_sum":float(terms[:,sel].double().sum())})
        scope.rows.append({"tick":int(scope.core.chemistry.tick),"column_id":cid,
            "batch_size":bsz,**counts,"effective":effective,
            "input_sha256":data_sha256(x2),"gate_sha256":data_sha256((pre,post)),
            "native_ff_drive_sha256":data_sha256(drive),"native_ff_drive_l1":float(drive.double().abs().sum()),
            "native_ampa_sha256":data_sha256(ampa),"native_ampa_l1":float(ampa.double().abs().sum()),
            "nonzero_terms":int(terms.count_nonzero()),"term_sha256":data_sha256(terms),
            "subset_row_sha256":data_sha256(projected),"term_l1":float(terms.double().abs().sum()),
            "signed_sum":float(terms.double().sum()),"projected_subset_row_l1":float(projected.abs().sum()),
            "by_origin":by_origin})
