"""Cross-phase temporal acquisition, conditional reach only as a FIT filter."""
import numpy as np
from receptor import DIM
from eligibility import truncated_delta,permute_delta
from agn10_credit import groups,phase_bank,teacher
from agn10b_credit import acquire_zone
from agn10b_transport import Covector,guard_for
from agn10c_temporal import Spec,ARMS,ACTION_TICKS,DOSE

def temporal_zone(pairs,z,state):
    n=state.n;risk=np.zeros(n,bool);role=risk.copy();protect=list(state.witness.basis.T)
    rows=[p for p in pairs if p["step"]<ACTION_TICKS and z in p["zones"]]
    votes=phase_bank(rows,z,n)
    for pos,neg in votes.values():role|=pos|neg
    for _,a,b in groups(pairs,z):
        for x,y in zip(a,b,strict=True):
            risk|=(x["spikes"]!=0)!=(y["spikes"]!=0)
            v=x["feature"]-y["feature"];protect.append(v/max(1.,np.linalg.norm(v)))
    G=np.zeros((n,DIM));chem=[];protected=state.risk|risk;roles=state.role|role
    counts=dict(relative=0,one_tick=0,temporal=0,temporal_only=0,paired=0,events=0)
    for r in rows:
        t,confidence=teacher(votes,r["phase"],n);t[protected]=0
        a,b=r["zones"][z];x,y=a["point"],b["point"]
        if x is None or y is None:continue
        valid=(t!=0)&(t*(a["margin"]-b["margin"])>2e-6)&x.opened&y.opened&x.cert&y.cert
        valid&=(a["spikes"]!=0)==(b["spikes"]!=0)
        counts["relative"]+=int(valid.sum())
        reach=[]
        for e,sgn in zip((a,b),(t,-t),strict=True):
            p=e["point"];empty=np.zeros(n,bool)
            if not valid.any() or e["chemistry"]<=0 or p.metabolic<.05:reach.append(empty);continue
            tube,_=guard_for(p,sgn*valid,protected,roles);f=tube.fiber
            if not f.active:reach.append(empty);continue
            # Linearized individually necessary one-dose reach, not a
            # realized joint crossing and never CAL evidence.
            ids=f.ids;diag=np.zeros(n);diag[ids]=np.maximum(0.,1-np.sum(f.U**2,axis=1)-f.axis[ids]**2)
            cap=min(tube.max_chord(.45),DOSE/max(p.scale,1e-10))
            reach1=p.jacobian()*cap*np.sqrt(diag)
            peak=np.max(e["kernel"][:len(e["kernel"])-r["step"]],axis=0)
            gap=-sgn*e["margin"]/p.width
            missing=valid&(gap>0)&f.free
            one=missing&(gap<=reach1);long=missing&(gap<=reach1*peak)
            counts["one_tick"]+=int(one.sum());counts["temporal"]+=int(long.sum());counts["temporal_only"]+=int((long&~one).sum())
            reach.append(long)
        paired=reach[0]|reach[1];counts["paired"]+=int(paired.sum())
        if not paired.any():continue
        for e,sgn in zip((a,b),(t,-t),strict=True):
            if e["chemistry"]<=0 or e["point"].metabolic<.05:continue
            p=e["point"];peak=np.max(e["kernel"][:len(e["kernel"])-r["step"]],axis=0)
            width=p.width*peak
            weight=.25+.75*np.exp(-.5*(e["margin"]/width)**2)
            raw=sgn*paired*confidence*weight*e["chemistry"]
            G+=np.outer(raw,e["feature"]);chem.append(e["chemistry"]);counts["events"]+=1
    m,stats=truncated_delta(G,protect,float(np.mean(chem)) if chem else 0.,rank=1,cap=.4)
    return Covector(m,risk,role),counts|stats

def acquire(pairs,states):
    # Pre-registered selection: retain the AGN10B first-tick map wherever
    # nonzero; only empty zones may use cross-phase temporal reach credit.
    # This separates improved delivery from new map acquisition and prevents
    # CAL data from selecting the receiver. All candidates share its map.
    anchors=[];selected=[];evidence=[];legacy=[]
    first=[r for r in pairs if r["step"]==0]
    for z,state in enumerate(states):
        base,old,b=acquire_zone(first,z,state)
        new,c=temporal_zone(pairs,z,state)
        pick=base if base.receiver.rank else new
        # Context witnesses observed anywhere in FIT cannot be ignored.
        pick=Covector(pick.receiver,base.risk|new.risk,base.role|new.role)
        selected.append(pick);anchors.append(base);legacy.append(old)
        evidence.append(dict(zone=z,source="anchor" if base.receiver.rank else ("temporal" if new.receiver.rank else "none"),anchor=b,temporal=c,
                             anchor_norm=base.receiver.norm,temporal_norm=new.receiver.norm,selected_norm=pick.receiver.norm))
    return selected,anchors,legacy,evidence

def specs_for(states,atoms,seed,arms=ARMS):
    out={"base":[Spec(s) for s in states]}
    for k in arms:
        if k=="base":continue
        out[k]=[Spec(s,Covector(permute_delta(a.receiver,seed+z),a.risk,a.role) if k=="shuffled" else a,k)
                for z,(s,a) in enumerate(zip(states,atoms,strict=True))]
    return out
