"""Wave77: transport both certified slow endpoints through audited native clocks.

Reference tensors are research provenance, never native writes. Only the exact
native per-clock multiplier is applied; unexplained drift is never reanchored.
"""
import hashlib

PROTECTION_MODES=("scalar","protected","scaffold")


def decay_reference(values,mask,rate,dt,mode):
    """Same dtype, mask and ordered multiplication as the native FF decay."""
    import torch
    if mode=="scaffold":
        values.mul_(torch.where(mask,rate**dt,1.))
    elif mode=="protected":
        values.mul_(torch.where(mask,torch.full_like(values,rate**dt),torch.ones_like(values)))
    elif mode=="scalar":
        values.mul_(rate**dt)
    else:
        raise ValueError("Invalid native decay law")
    return values


def clock_match(a,b):
    """Compare transported reference law and endpoint hashes, not observed arm labels."""
    if a is None or b is None or a["start_tick"]!=b["start_tick"] or a["end_tick"]!=b["end_tick"]:
        return False
    fields=("column_id","contacts","calls","law_sha256","reference_sha256")
    return [{k:r[k] for k in fields} for r in a["columns"]]==[{k:r[k] for k in fields} for r in b["columns"]]


class SlowOriginTransport:
    def __init__(self,origin,clearance):
        import torch
        from .replay_excitability import _require
        from .replay_origin_cue import EpisodeOriginPlan
        _require(isinstance(origin,EpisodeOriginPlan) and origin.clearance is clearance and origin.transport_valid is None
                 and not getattr(clearance.core,"_evaluation_depth",0)
                 and int(clearance.core.chemistry.tick)==clearance.start_tick,
                 "Wave77 requires original awake certificate")
        self.origin,self.clearance,self.core=origin,clearance,clearance.core
        self.start,self.ticks=clearance.start_tick,clearance.ticks
        self.states={}
        self.sealed=False
        for sid,(syn,(ri,ci),a,b,parts) in origin.entries.items():
            _require(sid in clearance.columns and clearance.columns[sid][1] is syn,
                     "Wave77 mismatched native transport owner")
            actual=syn.w_slow[ri,ci]
            self.states[sid]={"a":a.clone(),"b":b.clone(),"a_ok":actual==a,"b_ok":actual==b,
                "last":self.start,"calls":0,"law":hashlib.sha256(),"initial":(a.double()-b.double()).abs(),
                "drift_contact_calls":0,"collapsed_contact_calls":0}

    def advance(self,syn,row,before,after,mask,protection_mode):
        """One proven native tick; advance both references before classification."""
        import torch
        from .replay_excitability import _require
        from .trainer_handoff import data_sha256
        if id(syn) not in self.states:
            return None
        e=self.origin.entries[id(syn)];s=self.states[id(syn)]
        _require(not self.sealed and e[0] is syn and row["tick"]==s["last"]+1
                 and row["tick"]<=self.start+self.ticks and row["column_id"]==self.clearance.columns[id(syn)][0]
                 and int(self.core.chemistry.tick)==row["tick"]
                 and protection_mode in PROTECTION_MODES,
                 "Wave77 duplicate or unmatched origin transport clock")
        ri,ci=e[1]
        with torch.no_grad():
            m=mask[ri,ci]
            s["a_ok"] &= before[ri,ci]==s["a"]
            s["b_ok"] &= before[ri,ci]==s["b"]
            rate,dt=row["slow_rate"],row["dt_ms"]
            if row["native_decay_enabled"]:
                decay_reference(s["a"],m,rate,dt,protection_mode)
                decay_reference(s["b"],m,rate,dt,protection_mode)
            s["a_ok"] &= after[ri,ci]==s["a"]
            s["b_ok"] &= after[ri,ci]==s["b"]
            distinct=s["a"]!=s["b"]
            a=s["a_ok"]&distinct
            b=s["b_ok"]&distinct
            unknown=distinct&~(a|b)
            s["drift_contact_calls"]+=int(unknown.sum())
            s["collapsed_contact_calls"]+=int((~distinct).sum())
            # Hash actual selected-contact mask + native law for each tick.
            # No current endpoint value or arm identifier enters this digest.
            law=(row["tick"],rate,dt,protection_mode,row["native_decay_enabled"],
                 row["decay_authorized"],data_sha256(m))
            s["law"].update(repr(law).encode("ascii")+b"\n")
            s["last"]=row["tick"];s["calls"]+=1
            return {"contacts":int(distinct.numel()),"intact":int(a.sum()),"reversed":int(b.sum()),
                "collapsed":int((~distinct).sum()),"unrecognized":int(unknown.sum())}

    def seal(self):
        """Bind immutable transported references only after the actual hold."""
        import copy
        import torch
        from .replay_excitability import _require
        from .trainer_handoff import data_sha256
        _require(not self.sealed and int(self.core.chemistry.tick)==self.start+self.ticks
                 and all(s["last"]==self.start+self.ticks and s["calls"]==self.ticks for s in self.states.values()),
                 "Wave77 incomplete origin transport")
        self.sealed=True
        bound=copy.copy(self.origin);bound.entries={};bound.transport_valid={}
        rows=[]
        with torch.no_grad():
            for sid,(syn,indices,_,_,parts) in self.origin.entries.items():
                s=self.states[sid];a,b=s["a"],s["b"];ri,ci=indices
                distinct=a!=b
                current=syn.w_slow[ri,ci]
                va=s["a_ok"]&distinct&(current==a)
                vb=s["b_ok"]&distinct&(current==b)
                unknown=distinct&~(va|vb)
                qualified=parts.sum(0)>0
                end=(a.double()-b.double()).abs()
                bound.entries[sid]=(syn,indices,a.clone(),b.clone(),parts)
                bound.transport_valid[sid]=(va.clone(),vb.clone())
                rows.append({"column_id":self.clearance.columns[sid][0],"contacts":int(a.numel()),
                    "calls":s["calls"],"law_sha256":s["law"].hexdigest(),
                    "reference_sha256":data_sha256((a,b)),
                    "intact":int(va.sum()),"reversed":int(vb.sum()),
                    "collapsed":int((~distinct).sum()),"unrecognized":int(unknown.sum()),
                    "qualified_distinct":int((qualified&distinct).sum()),
                    "qualified_intact":int((qualified&va).sum()),"qualified_reversed":int((qualified&vb).sum()),
                    "initial_contrast_l1":float(s["initial"].sum()),"aged_contrast_l1":float(end.sum()),
                    "drift_contact_calls":s["drift_contact_calls"],"collapsed_contact_calls":s["collapsed_contact_calls"]})
        fields=("contacts","intact","reversed","collapsed","unrecognized","qualified_distinct",
                "qualified_intact","qualified_reversed","initial_contrast_l1","aged_contrast_l1",
                "drift_contact_calls","collapsed_contact_calls")
        return bound,{"start_tick":self.start,"end_tick":self.start+self.ticks,
            "columns":rows,**{k:sum(r[k] for r in rows) for k in fields},
            "semantics":"exact_dual_reference_native_clock_transport_no_reanchoring"}
