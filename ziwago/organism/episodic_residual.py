"""Wave60: opt-in previous-window activity, addressed by an authenticated CA3 pole.

No target, logits, next-token trace entry, or new learned decoder path.
The bounded bank is experimental, owner-bound and never checkpoint state.
"""
from collections import Counter
import math
from .context_reinstatement import prefix_gate, MIN_RESONANCE

ARMS = ("residual_observe", "residual_stored", "residual_live")
MAX_ADDRESSES = 64
MAX_SAMPLES = 3
MIN_RESIDUAL = .10
BLEND = .25


def _sha(value):
    from .trainer_handoff import data_sha256
    return data_sha256(value)


def _valid_vector(value):
    import torch
    return (isinstance(value,torch.Tensor) and value.ndim==1 and value.numel()==64
            and bool(torch.isfinite(value).all()) and float(value.norm())>0.)


class ResidualBank:
    """Bounded rolling train-only means of physically observed prior L5 windows."""
    def __init__(self, core):
        self.core=core
        self._entries={}
        self._last_tick=-1
        self._sealed=False
        self._status=Counter()

    @property
    def sealed(self):
        return self._sealed

    def stage(self,core,prefix,pos,l5,eventful,meta,tick,presented_input):
        """Snapshot BEFORE teacher credit. Address contains only the input prefix."""
        if (core is not self.core or self.sealed or not core.learning_enabled
                or not core.life.training_active or getattr(core,"_evaluation_depth",0)
                or type(tick) is not int or tick<=self._last_tick or len(prefix)!=pos):
            raise RuntimeError("Invalid residual training window")
        ro=core.dendritic_plateau_readout
        idx,res=meta.get("ca3_pole_idx"),meta.get("ca3_match_resonance")
        if not eventful:
            return None,"eventless"
        if not _valid_vector(l5):
            return None,"zero_or_invalid_activity"
        if (meta.get("ca3_trace_status")!="unique" or type(idx) is not int
                or not 0<=idx<len(ro.w_ca3_attractors)
                or type(res) not in (int,float) or not math.isfinite(res) or res<MIN_RESONANCE):
            return None,"unqualified_pole"
        if pos and tuple(ro.episode_trace(idx)[:pos])!=tuple(prefix):
            return None,"prefix_mismatch"
        value=l5.detach().clone().cpu()
        key=(idx,_sha(ro.w_ca3_attractors[idx]),tuple(prefix))
        sample={"tick":tick,"input_sha256":_sha(presented_input),
                "activity_sha256":_sha(value),"activity":value}
        return (key,sample),"candidate"

    def consume(self,candidate,status,*,scored):
        if self.sealed or type(scored) is not bool:
            raise RuntimeError("Invalid residual receipt")
        if candidate is None:
            self._status[status]+=1
            return {"status":status}
        if not scored:
            self._status["unscored"]+=1
            return {"status":"unscored"}
        key,sample=candidate
        if sample["tick"]<=self._last_tick or (key not in self._entries and len(self._entries)>=MAX_ADDRESSES):
            raise RuntimeError("Residual bank admission exceeds provenance or capacity")
        values=self._entries.setdefault(key,[])
        values.append(sample)
        del values[:-MAX_SAMPLES]
        self._last_tick=sample["tick"]
        self._status["recorded"]+=1
        return {"status":"recorded","pole_idx":key[0],"pole_sha256":key[1],
                "input_prefix":list(key[2]),**{k:v for k,v in sample.items() if k!="activity"}}

    def seal(self):
        if self.sealed:
            raise RuntimeError("Residual bank already sealed")
        self._sealed=True
        return self.summary()

    def summary(self):
        rows=[{"pole_idx":idx,"pole_sha256":digest,"input_prefix":list(prefix),
               "samples":[{**{k:v for k,v in s.items() if k!="activity"},
                           "actual_activity_sha256":_sha(s["activity"])} for s in samples]}
              for (idx,digest,prefix),samples in sorted(self._entries.items())]
        return {"sealed":self.sealed,"addresses":len(rows),"counts":dict(self._status),
                "entries":rows,"sha256":_sha(rows)}

    def find(self,core,pole_idx,pole,past_prefix):
        import torch
        if core is not self.core or not self.sealed:
            raise RuntimeError("Residual retrieval requires the sealed owning bank")
        rows=self._entries.get((pole_idx,_sha(pole),tuple(past_prefix)))
        if not rows:
            return None,None
        # The mean is of normalized, actual past cortical vectors, not labels.
        value=torch.stack([r["activity"] for r in rows]).mean(dim=0)
        return value,{"samples":len(rows),"last_tick":rows[-1]["tick"],
                      "activity_sha256":_sha(value)}


def orthogonal_residual(value,cues):
    """Stable Gram-Schmidt; abstain rather than normalize near-zero residuals."""
    import torch
    if not _valid_vector(value) or any(not isinstance(c,torch.Tensor) or c.shape!=value.shape
                                      or not bool(torch.isfinite(c).all()) for c in cues):
        return None,0.,0
    v=value.detach().to(dtype=torch.float64)
    basis=[]
    for cue in cues:
        x=cue.detach().to(v)
        raw=float(x.norm())
        if raw<=1e-12:
            continue
        x=x/raw
        for b in basis:
            x=x-x.dot(b)*b
        n=float(x.norm())
        if n>1e-6:
            basis.append(x/n)
    r=v.clone()
    for b in basis:
        r=r-r.dot(b)*b
    n=float(r.norm())
    ratio=min(1.,n/float(v.norm()))
    return (r/n if ratio>=MIN_RESIDUAL else None),ratio,len(basis)


def capture_live(probe,prefix,pos,l5,eventful):
    """Actual previous forward activity, same generation only, before any selection."""
    if probe.arm not in ARMS:
        return
    key=(pos,tuple(prefix))
    if key in probe.residual_live:
        # Multiple speculative windows at the same address are not committed
        # causal evidence. Fail closed for that address instead of choosing one.
        probe.residual_live[key]=None
        return
    probe.residual_live[key]=l5.detach().clone() if eventful and _valid_vector(l5) else None


def agreement_alpha(alpha, cosine):
    """Wave62: only positive past stored/live agreement authorizes a dose."""
    if (type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<=alpha<=BLEND
            or type(cosine) not in (int,float) or not math.isfinite(cosine) or not -1<=cosine<=1):
        raise ValueError("Invalid residual agreement evidence")
    return alpha*max(0.,cosine)


def residual_context(core,probe,ctx,prefix,pos,cue,poles,query,previous,*,agreement_gate=False,dose_fraction=1.):
    import torch
    import torch.nn.functional as F
    if type(agreement_gate) is not bool or agreement_gate and probe.arm!="residual_stored":
        raise ValueError("Agreement gating requires stored residual teacher")
    if dose_fraction not in (.25,.5,1.) or dose_fraction!=1. and not agreement_gate:
        raise ValueError("Invalid codec dose fraction")
    status,alpha_gate=prefix_gate(ctx,prefix,pos,len(poles))
    norm=float(cue.norm())
    row={"arm":probe.arm,"status":status,"alpha":0.,"norm_before":norm,"norm_after":norm,
         "stored_ratio":None,"live_ratio":None,"residual_cosine":None,"basis_rank":None,
         "max_abs_basis_cosine":None,"stored_activity":None}
    if agreement_gate:
        row.update(agreement_gate=True,alpha_unqualified=None,agreement_scale=None)
    if not alpha_gate:
        return cue,row
    if not _valid_vector(cue):
        row["status"]="unavailable_cue"
        return cue,row
    idx=ctx["pole_idx"]
    stored,receipt=probe.residual_bank.find(core,idx,poles[idx],prefix[:-1])
    live=probe.residual_live.get((pos-1,tuple(prefix[:-1])))
    row["stored_activity"]=receipt
    if stored is None or live is None:
        row["status"]="missing_stored" if stored is None else "missing_live"
        return cue,row
    cues=(query,previous,cue)
    a,ar,rank=orthogonal_residual(stored.to(cue),cues)
    b,br,_=orthogonal_residual(live.to(cue),cues)
    row.update(stored_ratio=ar,live_ratio=br,basis_rank=rank)
    if a is None or b is None:
        row["status"]="near_zero_residual"
        return cue,row
    row["residual_cosine"]=max(-1.,min(1.,float(a.dot(b))))
    row["max_abs_basis_cosine"]=max(abs(float(x.dot(F.normalize(c.detach().to(x),dim=0))))
        for x in (a,b) for c in cues if float(c.norm())>0)
    if probe.arm=="residual_observe":
        row["status"]="eligible_observe"
        return cue,row
    alpha=BLEND*min(1.,float(ctx["resonance"]))
    if agreement_gate:
        row.update(alpha_unqualified=alpha,agreement_scale=max(0.,row["residual_cosine"]))
        alpha=agreement_alpha(alpha,row["residual_cosine"])
        if not alpha:
            row["status"]="agreement_abstain"
            return cue,row
    alpha*=dose_fraction
    source=(a if probe.arm=="residual_stored" else b).to(cue)
    out=F.normalize((1-alpha)*F.normalize(cue,dim=0)+alpha*source,dim=0)*norm
    row.update(status="applied",alpha=alpha,norm_after=float(out.norm()))
    return out,row
