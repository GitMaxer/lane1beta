"""Role-relative covector acquisition and equal-dose joint FIT proxy.

Physical eligibility is based on actual earlier events and a necessary
coordinate reach envelope; the rank-one map itself stores comparator
credit, without multiplying by the FIT conductance Jacobian or chart.
"""
import numpy as np
from receptor import DIM,Receiver
from eligibility import truncated_delta,permute_delta
from agn10_credit import groups,phase_bank,teacher,acquire_zone as legacy_acquire
from agn10b_transport import Covector,Candidate,ARMS,guard_for,apply_atom,cohort

def acquire_zone(pairs,z,state):
    n=state.n;risk=np.zeros(n,bool);role=np.zeros(n,bool);protect=list(state.witness.basis.T)
    rows=[p for p in pairs if z in p["zones"]];votes=phase_bank(rows,z,n)
    for pos,neg in votes.values():role|=pos|neg
    for _,a,b in groups(pairs,z):
        for x,y in zip(a,b,strict=True):
            risk|=(x["spikes"]!=0)!=(y["spikes"]!=0)
            v=x["feature"]-y["feature"];protect.append(v/max(1.,np.linalg.norm(v)))
    protected=risk|state.risk;roles=role|state.role
    G=np.zeros((n,DIM));chem=[]
    stats=dict(zone=z,new_risk_cells=int(risk.sum()),role_witness_cells=int(role.sum()),relative_slots=0,
        eligible_slots=0,eligible_pairs=0,paired_credit_slots=0,gradient_endpoints=0,free_fibers=0)
    for row in rows:
        t,confidence=teacher(votes,row["phase"],n);t[protected]=0
        a,b=row["zones"][z]
        if a["point"] is None or b["point"] is None:continue
        x,y=a["point"],b["point"]
        valid=(t!=0)&(t*(a["margin"]-b["margin"])>2e-6)&x.opened&y.opened&x.cert&y.cert
        valid&=(a["spikes"]!=0)==(b["spikes"]!=0)
        stats["relative_slots"]+=int(valid.sum())
        if not valid.any():continue
        reachable=[]
        for r,sign in zip((a,b),(t,-t),strict=True):
            p=r["point"];empty=np.zeros(n,bool)
            if r["chemistry"]<=0 or p.metabolic<.05:reachable.append(empty);continue
            # This teacher-conditioned tube is only a necessary FIT envelope;
            # live action constructs its own guard from the stored covector.
            tube,_=guard_for(p,sign*valid,protected,roles)
            if not tube.fiber.active:reachable.append(empty);continue
            stats["free_fibers"]+=1
            lo,hi=tube.fiber.bounds();g=p.physical(p.direction).astype(float)
            ml=r["realized"](np.maximum(0.,g+p.scale*lo));mh=r["realized"](np.minimum(8.,g+p.scale*hi))
            sp=r["spikes"]!=0
            missing=((sign>0)&~sp)|((sign<0)&sp)
            ok=valid&missing&(np.where(sign>0,mh,-ml)>2e-6)&(abs(r["slope"])>1e-10)
            stats["eligible_slots"]+=int(ok.sum());reachable.append(ok)
        paired=reachable[0]|reachable[1]
        stats["eligible_pairs"]+=int(paired.sum())
        if not paired.any():continue
        # Both endpoints contribute opposite *relative* covectors on a
        # physically supported pair; no absolute sister spike is copied.
        for r,sign in zip((a,b),(t,-t),strict=True):
            p=r["point"];c=r["chemistry"]
            if c<=0 or p.metabolic<.05:continue
            weight=.25+.75*np.exp(-.5*(r["margin"]/p.width)**2)
            raw=sign*paired*confidence*weight*c
            G+=np.outer(raw,r["feature"])
            stats["paired_credit_slots"]+=int(np.count_nonzero(raw));stats["gradient_endpoints"]+=1;chem.append(c)
    ready=float(np.mean(chem)) if chem else 0.
    m,e=truncated_delta(G,protect,ready,rank=1,cap=.4)
    legacy,le=legacy_acquire(pairs,z,state)
    stats.update(e,readiness=ready,covector_norm=float(np.linalg.norm(G)),legacy_norm=legacy.receiver.norm,
        legacy_eligible=le["eligible_slots"])
    return Covector(m,risk,role),legacy.receiver,stats

def specs_for(s,a,old,seed):
    control=Covector(permute_delta(a.receiver,seed),a.risk,a.role)
    legacy=Covector(old,a.risk,a.role)
    return dict(base=s,learned=Candidate(s,a,"learned"),pullback=Candidate(s,a,"pullback"),
        frozen=Candidate(s,a,"frozen"),shuffled=Candidate(s,control,"shuffled"),
        static=Candidate(s,a,"static"),legacy=Candidate(s,legacy,"legacy"))

def prediction(r,d,active):
    p=r["point"];sp=r["spikes"]!=0
    if not active or p is None:return sp.copy(),r["margin"].copy(),False
    m=np.asarray(r["realized"](p.physical(d)),float)
    valid=p.opened&p.cert&(sp==(r["margin"]>0))
    return np.where(valid,m>0,sp),m,True

def summary():
    return dict(quartets=0,active_endpoints=0,context_available=0,context_lost=0,
        new_role_bits=0,lost_role_bits=0,new_count_neutral_pairs=0,predicted_crossings=0,
        margin_toward=0,margin_away=0,expected_utility=0.)

def score(s,rr,pp,teach,risk):
    base=[r["spikes"]!=0 for r in rr];new=[x[0] for x in pp]
    s["quartets"]+=1;s["active_endpoints"]+=sum(x[2] for x in pp)
    s["predicted_crossings"]+=sum(int(np.count_nonzero(x!=y)) for x,y in zip(base,new,strict=True))
    for i,j in ((0,2),(1,3)):
        old=base[i].astype(int)-base[j].astype(int);v=new[i].astype(int)-new[j].astype(int)
        s["context_available"]+=int(np.count_nonzero(old))
        s["context_lost"]+=int(np.count_nonzero((old!=0)&(old!=v)))
    for i,j in ((0,1),(2,3)):
        old=base[i].astype(int)-base[j].astype(int);v=new[i].astype(int)-new[j].astype(int)
        before=rr[i]["margin"]-rr[j]["margin"];after=pp[i][1]-pp[j][1]
        target=np.sign(before);supported=(abs(before)>2e-6)&(target==teach)&(teach!=0)&~risk
        s["new_role_bits"]+=int(np.count_nonzero((old==0)&(v==target)&supported))
        s["lost_role_bits"]+=int(np.count_nonzero((old!=0)&(v!=old)))
        s["margin_toward"]+=int(np.count_nonzero(supported&(target*(after-before)>2e-6)))
        s["margin_away"]+=int(np.count_nonzero(supported&(target*(after-before)<-2e-6)))
        s["new_count_neutral_pairs"]+=int(not np.any(old) and np.any(v) and new[i].sum()==new[j].sum())

def passes(s):
    return bool(s["active_endpoints"] and s["new_role_bits"]>0 and s["context_lost"]==0 and s["lost_role_bits"]==0)

def joint_screen(pairs,states,atoms,legacy,seed):
    solo=summary();matched={k:summary() for k in ARMS[1:]};matched_available=0;legacy_available=0
    for z,(s,a,old) in enumerate(zip(states,atoms,legacy,strict=True)):
        if a.receiver.rank==0:continue
        risk=s.risk|a.risk;role=s.role|a.role
        bank=phase_bank([p for p in pairs if z in p["zones"]],z,s.n)
        maps=specs_for(s,a,old,seed+z)
        for ph,x,y in groups(pairs,z):
            teach,_=teacher(bank,ph,s.n);rr=(*x,*y);ss=[];pp={k:[] for k in matched}
            for r in rr:
                p=r["point"]
                if p is None:
                    ss.append(prediction(r,None,False))
                    for k in pp:pp[k].append(prediction(r,None,False))
                    continue
                new,g=apply_atom(p,a,risk,role);solo["expected_utility"]+=g["utility"]
                ss.append(prediction(r,new.direction,g["chord"]>0))
                ds,g=cohort(p,s,maps);matched_available+=int(g["chord"]>0);legacy_available+=int(g["legacy_matched"])
                for k in pp:
                    active=g["chord"]>0 and (k!="legacy" or g["legacy_matched"])
                    matched[k]["expected_utility"]+=g["expected_utility"][k]
                    pp[k].append(prediction(r,ds[k],active))
            score(solo,rr,ss,teach,risk)
            for k in pp:score(matched[k],rr,pp[k],teach,risk)
    solo["passed"]=passes(solo)
    for s in matched.values():s["passed"]=passes(s)
    # Strict prior AGN-10 gate preserved on independently executable
    # candidate; matched FIT is a measured diagnostic, not a second teacher.
    return dict(passed=bool(solo["passed"] and matched_available>0),
        standalone=solo,matched=matched,matched_available=matched_available,legacy_available=legacy_available)
