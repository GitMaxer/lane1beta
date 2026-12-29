"""Wave75 local redistribution by native pre-step basal voltage.

No external temporal state: the native slow dendrite already integrates
preceding physical input and participates in native trajectory rollback.
"""
import math

DENDRITIC_MODES=("cue_instant","cue_dendritic","cue_dendritic_diffuse")
MAX_DENDRITIC_MV=1.
EVIDENCE_HALF=.1
HISTORY_HALF_MV=10.


def history_gate(voltage, rest):
    if not math.isfinite(voltage) or not math.isfinite(rest):
        raise ValueError("Nonfinite native dendrite")
    dep=max(0.,voltage-rest)
    return dep/(dep+HISTORY_HALF_MV)


def instant_shift(share, direct):
    if not (math.isfinite(share) and math.isfinite(direct) and 0<=share<=1 and direct>=0):
        raise ValueError("Invalid live cue")
    evidence=share*direct/(direct+.25)
    return MAX_DENDRITIC_MV*evidence/(evidence+EVIDENCE_HALF)


def proposals(share,direct,eligible,pre_v_d,rest):
    """Same nominal budget per sample. Only supported rows exchange dose.

    Donors below the dose-weighted dendritic mean give at most their own
    dose; receivers above it take at most their per-cell headroom. No gap,
    target, decoder, soma voltage or future event enters the policy.
    """
    import torch
    from .replay_excitability import _require,DRIVE_HALF
    _require(share.ndim==2 and share.shape==direct.shape==eligible.shape==pre_v_d.shape
             and eligible.dtype==torch.bool and math.isfinite(rest)
             and bool(torch.isfinite(share).all() and torch.isfinite(direct).all()
                      and torch.isfinite(pre_v_d).all())
             and bool(((share>=0)&(share<=1)&(direct>=0)).all()),"Wave75 invalid native evidence")
    d=direct.double();live=eligible&(d>0);supported=live&(share>0)
    signal=share.double()*d/(d+DRIVE_HALF)
    base=torch.where(supported,MAX_DENDRITIC_MV*signal/(signal+EVIDENCE_HALF),0.)
    dep=(pre_v_d.double()-rest).clamp_min(0.)
    h=dep/(dep+HISTORY_HALF_MV)
    total=base.sum(1,keepdim=True)
    tiny=torch.finfo(torch.float64).tiny
    mean=(base*h).sum(1,keepdim=True)/total.clamp_min(tiny)
    donor=base*(mean-h).clamp_min(0.)
    receiver=torch.where(supported,(MAX_DENDRITIC_MV-base)*(h-mean).clamp_min(0.),0.)
    supply,room=donor.sum(1,keepdim=True),receiver.sum(1,keepdim=True)
    transfer=torch.minimum(supply,room)
    moved=(base-donor*(transfer/supply.clamp_min(tiny))
           +receiver*(transfer/room.clamp_min(tiny))).clamp(0.,MAX_DENDRITIC_MV)
    diffuse=torch.where(live,total/live.sum(1,keepdim=True).clamp_min(1),0.)
    _require(bool(torch.allclose(moved.sum(1),total[:,0],rtol=0.,atol=1e-10)
                  and torch.allclose(diffuse.sum(1),total[:,0],rtol=0.,atol=1e-10)
                  and (moved[~supported]==0).all() and (diffuse[~live]==0).all()),
             "Wave75 local allocation violated budget/support")
    return {"cue_instant":base,"cue_dendritic":moved,"cue_dendritic_diffuse":diffuse},h,transfer
