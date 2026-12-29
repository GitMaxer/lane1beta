"""Wave74: bounded, live cue-overlap modulation of native effective threshold.

Fixed certified contact support comes from Wave73, but the signal is the
CURRENT native transmitted FF terms. No target, comparator gap, second drive,
extra spike, decoder action, or durable parameter write is used.
"""
import math

CUE_MODES=("cue_local","cue_diffuse")
MAX_SHIFT_MV=.25
DRIVE_HALF=.25
ENERGY_FLOOR=.65


def local_shift(share, direct, *, energy, awake, refractory_open, metabolic_open):
    """Scalar contract for the continuous, gap-independent proposal."""
    if not all(math.isfinite(x) for x in (share,direct,energy)) or not 0<=share<=1 or direct<0:
        raise ValueError("Invalid Wave74 local cue evidence")
    if not (awake and refractory_open and metabolic_open and energy>=ENERGY_FLOOR):
        return 0.
    return MAX_SHIFT_MV*share*direct/(direct+DRIVE_HALF)


def _require(ok,message):
    if not ok:
        raise RuntimeError(message)


class ReplayCuePlan:
    def __init__(self, clearance, *, dendritic=False, origin_journal=None):
        from .replay_clearance import ClearancePlan
        _require(isinstance(clearance,ClearancePlan),"Wave74 requires certified Wave73 support")
        _require(type(dendritic) is bool,"Wave75 invalid dendritic flag")
        self.dendritic=dendritic
        self.core=clearance.core
        self.entries={}
        self.origin_plan=None
        if origin_journal is not None:
            from .replay_origin_cue import EpisodeOriginPlan
            self.origin_plan=EpisodeOriginPlan(clearance,origin_journal)
        for sid,(cid,syn,mask,_,_,_) in clearance.columns.items():
            _require(sid==id(syn) and syn is self.core.moe_cortex.columns[cid].w_ff,
                     "Wave74 mismatched support owner")
            self.entries[sid]=(cid,syn,mask.nonzero(as_tuple=True))
        self.receipt={"support":clearance.receipt,"max_shift_mv":MAX_SHIFT_MV,
                      "drive_half":DRIVE_HALF,"energy_floor":ENERGY_FLOOR,
                      "semantics":"fixed_certified_support_live_positive_terms_not_origin_mass"}
        if dendritic:
            from .cue_dendritic import MAX_DENDRITIC_MV,EVIDENCE_HALF,HISTORY_HALF_MV
            self.receipt["dendritic"]={"max_shift_mv":MAX_DENDRITIC_MV,"evidence_half":EVIDENCE_HALF,
                "history_half_mv":HISTORY_HALF_MV,"semantics":"native_pre_step_basal_voltage_equal_nominal_local_budget"}
        if self.origin_plan is not None:
            self.receipt["origin"]=self.origin_plan.receipt

    def signal(self,column,x,gate,raw,direct):
        """Measure contact-local terms using the real drive-time matrix/gates."""
        import torch
        from ..core.synapse import SPARSE_INPUT_THRESHOLD,SCAFFOLD_PLASTIC
        syn=column.w_ff
        _require(x is not None and raw is not None and x.ndim==2 and raw.ndim==2
                 and x.shape==(raw.shape[0],syn.n_pre) and raw.shape==direct.shape
                 and raw.shape[1]==syn.n_post and raw.device==direct.device==x.device
                 and bool(torch.isfinite(raw).all() and torch.isfinite(x).all()),
                 "Wave74 invalid native FF geometry")
        with torch.no_grad():
            positive=torch.zeros_like(raw,dtype=torch.float64)
            entry=self.entries.get(id(syn))
            opened=0
            term=None
            if entry is not None:
                cid,owner,(ri,ci)=entry
                _require(owner is syn and self.core.moe_cortex.columns[cid] is column
                         and ri.device==ci.device==x.device,"Wave74 support owner drift")
                if gate is None:
                    pre=x.abs()>SPARSE_INPUT_THRESHOLD
                    post=torch.ones_like(raw,dtype=torch.bool)
                else:
                    pre,post=gate
                    _require(pre.shape==x.shape and post.shape==raw.shape
                             and pre.dtype==post.dtype==torch.bool,"Wave74 invalid native transmission gates")
                mutable=syn._mutable_weight_mask()
                if syn.enable_scaffold:
                    mutable &= syn.scaffold_state==SCAFFOLD_PLASTIC
                active=pre[:,ci]&post[:,ri]&mutable[ri,ci].unsqueeze(0)
                opened=int(active.sum())
                # Do not borrow a stale buffer when the actual sparse
                # projection skipped materialization, even after prior activity.
                if self.origin_plan is not None:
                    term=raw.new_zeros((raw.shape[0],ri.numel()),dtype=torch.float64)
                if opened:
                    w=syn.borrow_drive_weight()[ri,ci]
                    term=torch.where(active,x[:,ci]*w.unsqueeze(0),0.).double().clamp_min(0.)
                    positive.index_add_(1,ri,term)
            # Relative positive support is deliberately capped: with signed
            # cancellation the local numerator can exceed the raw net drive.
            # This is not a reconstruction of the native GEMM or an origin dose.
            raw64=raw.double()
            share=torch.where(raw64>0,(positive/raw64.clamp_min(torch.finfo(torch.float64).tiny)).clamp(0.,1.),0.)
            _require(bool(torch.isfinite(share).all()),"Wave74 nonfinite overlap")
            receipt={"open_contact_samples":opened,"positive_contact_term_l1":float(positive.sum())}
            if self.origin_plan is not None:
                episode_share,origin=self.origin_plan.signal(syn,term,raw)
                receipt["_episode_share"]=episode_share
                receipt["origin_evidence"]=origin
            return share,receipt


def threshold_proposal(mode, share, direct, eligible):
    """Per-sample equal nominal L1 local/diffuse proposals on one live frame."""
    import torch
    _require(mode in ("observe",*CUE_MODES) and share.shape==direct.shape==eligible.shape
             and share.ndim==2 and eligible.dtype==torch.bool
             and bool(torch.isfinite(share).all() and torch.isfinite(direct).all())
             and bool(((share>=0)&(share<=1)&(direct>=0)).all()),"Wave74 invalid proposal inputs")
    direct=direct.double()
    live=eligible & (direct>0)
    local=torch.where(live,MAX_SHIFT_MV*share.double()*direct/(direct+DRIVE_HALF),0.)
    # Each batch sample and column stays independent. Never move an allowance
    # onto a silent or closed cell or between examples.
    total=local.sum(dim=1,keepdim=True)
    diffuse=torch.where(live,total/live.sum(dim=1,keepdim=True).clamp_min(1),0.)
    selected=local if mode=="cue_local" else diffuse if mode=="cue_diffuse" else torch.zeros_like(local)
    _require(bool((selected>=0).all() and (selected<=MAX_SHIFT_MV+1e-12).all())
             and bool(torch.allclose(local.sum(dim=1),diffuse.sum(dim=1),rtol=0.,atol=1e-10)),
             "Wave74 unequal nominal per-sample dose")
    return selected,local,live


def apply_proposal(theta, selected, *, max_shift=MAX_SHIFT_MV):
    """Round toward zero dose, never exceed the represented local allowance."""
    import torch
    _require(theta.shape==selected.shape and theta.is_floating_point()
             and bool(torch.isfinite(theta).all() and torch.isfinite(selected).all())
             and math.isfinite(max_shift) and 0<max_shift<=1.
             and bool(((selected>=0)&(selected<=max_shift+1e-12)).all()),
             "Wave74 invalid threshold proposal")
    if not bool(selected.count_nonzero()):
        return theta,torch.zeros_like(selected)
    shifted=(theta.double()-selected).to(theta.dtype)
    excess=theta.double()-shifted.double()>selected
    shifted=torch.where(excess,torch.nextafter(shifted,theta),shifted)
    actual=theta.double()-shifted.double()
    _require(bool(((actual>=0)&(actual<=selected)&(actual<=max_shift)).all()),
             "Wave74 represented shift escaped local allowance")
    return shifted,actual
