"""Cross-phase actual FIT evidence, local joint feasibility before CAL.

The local optimizer never sees tokens, CAL/HELD outcomes or a future noise
word. Post-event prediction is used only to reject a FIT proposal.
"""
import numpy as np
from receptor import DIM,Receiver
from eligibility import truncated_delta
from agn10_manifold import Atom,Tube,apply_atom

def phase_witness(a,b):
    e=(a["spikes"]!=0).astype(float)-(b["spikes"]!=0).astype(float)
    if a["point"] is None or b["point"] is None:return np.zeros_like(e)
    x,y=a["point"],b["point"]
    valid=x.opened&y.opened&x.cert&y.cert&(abs(a["slope"])>1e-10)&(abs(b["slope"])>1e-10)
    return np.where(valid,e,0.)

def groups(pairs,z):
    if len(pairs)%2 or any(pairs[i]["phase"]!=pairs[i+1]["phase"] for i in range(0,len(pairs),2)):
        raise ValueError("physical quartet provenance")
    for i in range(0,len(pairs),2):
        a,b=[p["zones"].get(z) for p in pairs[i:i+2]]
        if a is not None and b is not None:yield pairs[i]["phase"],a,b

def phase_bank(rows,z,n):
    votes={}
    for p in rows:
        t=phase_witness(*p["zones"][z]);pos,neg=votes.setdefault(p["phase"],(np.zeros(n,bool),np.zeros(n,bool)))
        pos|=t>0;neg|=t<0
    return votes

def teacher(votes,ph,n):
    other=[v for h,v in votes.items() if h!=ph]
    if not other:return np.zeros(n),np.zeros(n)
    pos=np.sum([v[0] for v in other],axis=0);neg=np.sum([v[1] for v in other],axis=0)
    own_pos,own_neg=votes[ph];t=np.where((pos>0)&(neg==0)&~own_neg,1.,np.where((neg>0)&(pos==0)&~own_pos,-1.,0.))
    return t,np.minimum(1.,.5*(pos+neg))

def acquire_zone(pairs,z,state):
    n=state.n;risk=np.zeros(n,bool);protect=list(state.witness.basis.T)
    rows=[p for p in pairs if z in p["zones"]]
    votes=phase_bank(rows,z,n)
    for ph,a,b in groups(pairs,z):
        for x,y in zip(a,b,strict=True):
            risk|=(x["spikes"]!=0)!=(y["spikes"]!=0)
            v=x["feature"]-y["feature"];protect.append(v/max(1.,np.linalg.norm(v)))
    G=np.zeros((n,DIM));chem=[]
    protected=risk|state.risk
    stats=dict(zone=z,new_risk_cells=int(risk.sum()),all_risk_cells=int(protected.sum()),
        relative_slots=0,eligible_slots=0,hard_eligible_slots=0,adaptive_only_eligible=0,released_compensation_cells=0,free_fibers=0,gradient_endpoints=0)
    for row in rows:
        ph=row["phase"];t,confidence=teacher(votes,ph,n)
        # Protected neurons provide compensation within the tube, not
        # absolute sister-spike targets. A conflicting contrast earns no credit.
        t[protected]=0
        a,b=row["zones"][z]
        if a["point"] is None or b["point"] is None:continue
        x,y=a["point"],b["point"]
        valid=(t!=0)&(t*(a["margin"]-b["margin"])>2e-6)&x.opened&y.opened&x.cert&y.cert
        valid&=(a["spikes"]!=0)==(b["spikes"]!=0)
        stats["relative_slots"]+=int(valid.sum())
        if not valid.any():continue
        for r,sign in zip((a,b),(t,-t),strict=True):
            p=r["point"];c=r["chemistry"]
            if c<=0 or p.metabolic<.05:continue
            tube=Tube(p,protected)
            stats["released_compensation_cells"]+=tube.released
            if not tube.fiber.active:continue
            stats["free_fibers"]+=1
            lo,hi=tube.fiber.bounds()
            # Necessary individual envelope at the maximum allowed turn,
            # NOT a claim that all coordinates can reach simultaneously.
            g=p.physical(p.direction).astype(float)
            ml=r["realized"](np.maximum(0.,g+p.scale*lo))
            mh=r["realized"](np.minimum(8.,g+p.scale*hi))
            sp=r["spikes"]!=0;slope=r["slope"]
            missing=((sign>0)&~sp)|((sign<0)&sp)
            ok=valid&missing&(np.where(sign>0,mh,-ml)>2e-6)&(abs(slope)>1e-10)
            stats["eligible_slots"]+=int(ok.sum())
            hard=Tube(p,protected,"hard")
            hlo,hhi=hard.fiber.bounds()
            hml=r["realized"](np.maximum(0.,g+p.scale*hlo))
            hmh=r["realized"](np.minimum(8.,g+p.scale*hhi))
            hok=valid&missing&(np.where(sign>0,hmh,-hml)>2e-6)&(abs(slope)>1e-10)&hard.fiber.active
            stats["hard_eligible_slots"]+=int(hok.sum())
            stats["adaptive_only_eligible"]+=int((ok&~hok).sum())
            if not ok.any():continue
            width=np.sqrt(p.sd**2+.025**2)
            raw=sign*slope*p.scale*c*ok*confidence*np.exp(-.5*(r["margin"]/width)**2)
            G+=np.outer(p.weights*tube.fiber.tangent(raw),r["feature"])
            chem.append(c);stats["gradient_endpoints"]+=1
    ready=float(np.mean(chem)) if chem else 0.
    m,e=truncated_delta(G,protect,ready,rank=1,cap=.4)
    atom=Atom(m,risk)
    stats.update(e,readiness=ready,gradient_norm=float(np.linalg.norm(G)))
    return atom,stats

def predicted_rec(r,atom,risk):
    p=r["point"];sp=r["spikes"]!=0
    if p is None or atom.receiver.rank==0:return sp.copy(),r["margin"].copy(),False
    q,s=apply_atom(p,atom,risk)
    if s["chord"]<=0:return sp.copy(),r["margin"].copy(),False
    m=np.asarray(r["realized"](q.physical(q.direction)),float)
    # Only open/monotone coordinates whose actual baseline emitted bit
    # agrees with realized comparator are eligible for a predicted crossing.
    valid=p.opened&p.cert&(sp==(r["margin"]>0))
    new=np.where(valid,m>0,sp)
    return new,m,True

def joint_screen(pairs,states,atoms):
    """Test one proposed map on full FIT quartets with frozen innovations.
    This is a joint counterfactual proxy, not an actual extra physical tick.
    Report both observed role directions and context flips, never count a
    proxy as an acquired skill.
    """
    s=dict(quartets=0,active_endpoints=0,context_available=0,context_lost=0,
           new_role_bits=0,lost_role_bits=0,new_count_neutral_pairs=0,
           predicted_crossings=0,margin_toward=0,margin_away=0)
    for z,(state,atom) in enumerate(zip(states,atoms,strict=True)):
        if atom.receiver.rank==0:continue
        risk=state.risk|atom.risk
        votes=phase_bank([p for p in pairs if z in p["zones"]],z,state.n)
        for ph,a,b in groups(pairs,z):
            teach,_=teacher(votes,ph,state.n)
            rr=(*a,*b);base=[r["spikes"]!=0 for r in rr]
            pp=[predicted_rec(r,atom,risk) for r in rr]
            new=[x[0] for x in pp];s["quartets"]+=1
            s["active_endpoints"]+=sum(x[2] for x in pp)
            s["predicted_crossings"]+=sum(int(np.count_nonzero(x!=y)) for x,y in zip(base,new,strict=True))
            for i,j in ((0,2),(1,3)):
                old=base[i].astype(int)-base[j].astype(int);v=new[i].astype(int)-new[j].astype(int)
                s["context_available"]+=int(np.count_nonzero(old))
                s["context_lost"]+=int(np.count_nonzero((old!=0)&(old!=v)))
            for i,j in ((0,1),(2,3)):
                old=base[i].astype(int)-base[j].astype(int);v=new[i].astype(int)-new[j].astype(int)
                before=rr[i]["margin"]-rr[j]["margin"];after=pp[i][1]-pp[j][1]
                # Relative role direction already present in observed FIT
                # margins; count genuinely newly aligned crossing slots.
                target=np.sign(before);supported=(abs(before)>2e-6)&(target==teach)&(teach!=0)&~risk
                s["new_role_bits"]+=int(np.count_nonzero((old==0)&(v==target)&supported))
                s["lost_role_bits"]+=int(np.count_nonzero((old!=0)&(v!=old)))
                s["margin_toward"]+=int(np.count_nonzero(supported&(target*(after-before)>2e-6)))
                s["margin_away"]+=int(np.count_nonzero(supported&(target*(after-before)<-2e-6)))
                s["new_count_neutral_pairs"]+=int(not np.any(old) and np.any(v) and new[i].sum()==new[j].sum())
    # No synthetic promotion: an active joint crossing with no observed
    # context or established role loss only admits a real independent CAL.
    s["passed"]=bool(s["active_endpoints"] and s["new_role_bits"]>0 and s["context_lost"]==0 and s["lost_role_bits"]==0)
    return s
