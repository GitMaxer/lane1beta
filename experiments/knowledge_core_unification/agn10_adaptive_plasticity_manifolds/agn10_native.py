"""AGN-10 actual stochastic Flat forks and experimental local consolidation.

No production defaults are changed. A/B/C share only physically admitted
receptor atoms; HELD never writes. Failed proposals leave the stable digest
unchanged. No learned language/EOS claim on these role/context fixtures.
"""
import argparse,json,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import receiver_adapter as ra
from wide_source import WideSource
from scaled_owner import scaled_owner
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_acquisition import panel
from native_campaign import aggregate
from native_consolidation import FIT,CAL,HELD,NAMES,FP,CP,HP,RP
from native_distribution import CONFIRM,CONF_PHASE
from homeostatic_gate import arm_gate
from eligibility import permute_delta
from agn10_manifold import Stable,Atom,Candidate,pack
from agn10_credit import acquire_zone,joint_screen

ARMS=("base","learned","shuffled","static","unlocked","hard")
SOLO_PHASE=(6,16,37,71)

def vec(x):return x.detach().cpu().numpy().reshape(-1).copy()

def certificate(pre):
    s=pre.base.state;c=pre.base.cfg;mods=pre.base.mods
    nonnegative=all(float(x)>=0 for x in (c["g_l"],c["g_d"],mods.get("p_rel",1.),mods.get("scco_basal_gain",1.),mods.get("a1_gain",1.)))
    return (vec(s["v_d"])<=c["e_exc"])&(vec(s["v_s"])<=c["e_exc"])&(c["e_l"]<=c["e_exc"])&nonnegative

@contextmanager
def manifold_scope(capture=False):
    old_pack=ra.receiver_pack;old_dist=ra.distribution;old_events=ra.ReceiverAdapter.events
    pending=None;points={}
    stats=dict(pack_calls=0,active_calls=0,hard_matched_calls=0,released_cells=0,
        adaptive_free_cells=0,hard_free_cells=0,correction_norm_max=0.,
        changed_cells={k:0 for k in ARMS[1:]})
    def dist(pre,g):
        nonlocal pending
        pending=(pre,g)
        return old_dist(pre,g)
    def packed(g,alpha,branch,ff,contacts,weights,maps):
        nonlocal pending
        if pending is None:raise RuntimeError("antecedent missing")
        pre,t=pending;pending=None
        def expected(y,pre=pre,t=t):
            yy=torch.as_tensor(np.asarray(y).reshape(t.shape),dtype=t.dtype,device=t.device)
            m,_=ra.predict(pre.base,yy)
            return vec(m+pre.gamma*(pre.old_noise*pre.retention))
        s=pre.base.state
        budget=float(np.mean(np.clip(vec(s["energy"]),0,1)*(1-np.clip(vec(s["ado_i"]),0,1))))
        opened=vec(pre.base.open_mask).astype(bool);sd=vec(pre.gamma.abs()*pre.innovation)
        ys,a,d,chart=pack(g,alpha,branch,ff,contacts,weights,maps,opened,certificate(pre),sd,budget,expected)
        if capture:points[id(pre)]=chart["point"]
        stats["pack_calls"]+=1
        z=chart["stats"]
        stats["released_cells"]+=z["released"];stats["adaptive_free_cells"]+=z["free"];stats["hard_free_cells"]+=z["hard_free"]
        if z["chord"]>0:
            stats["active_calls"]+=1;stats["hard_matched_calls"]+=int(z["hard_matched"])
            stats["correction_norm_max"]=max(stats["correction_norm_max"],float(np.linalg.norm(ys["learned"].astype(float)-ys["base"])))
            for k in ARMS[1:]:stats["changed_cells"][k]+=int(np.count_nonzero(ys[k]!=ys["base"]))
        return ys,a,d,chart
    def events(self,row,diag):
        records=old_events(self,row,diag)
        for br in row["branches"]:
            z=br["zone"];r=records[z];p=points.pop(id(self.pre[z]))
            r["point"]=p
            if p is None:continue
            g=np.asarray(br["tree_conductance"],float).reshape(-1)
            offset=r["margin"]-p.expected(g)
            # Post-event realized noise ONLY for offline FIT screening.
            def realized(y,p=p,offset=offset):return p.expected(y)+offset
            r["realized"]=realized
        return records
    ra.distribution=dist;ra.receiver_pack=packed
    if capture:ra.ReceiverAdapter.events=events
    try:yield stats
    finally:
        ra.distribution=old_dist;ra.receiver_pack=old_pack;ra.ReceiverAdapter.events=old_events

def evaluate(q,src,seed,w,mw,name,groups,phases,specs,matched=False,collect=False):
    with manifold_scope() as stats:
        p,_,features=panel(q,src,seed,w,mw,name,groups,phases,specs,"base",collect=collect)
    n=len(specs)
    if stats["pack_calls"]%n or stats["active_calls"]%n or stats["hard_matched_calls"]%n:
        raise RuntimeError("physical cohort denominator")
    stats.update(matched_physical_slots=stats["pack_calls"]//n,active_physical_slots=stats["active_calls"]//n,
                 hard_matched_physical_slots=stats["hard_matched_calls"]//n)
    p["manifold"]=stats
    metrics=aggregate(p);gates={k:arm_gate(p,k) for k in specs if k!="base"}
    changes={}
    for k in gates:
        rr=[r["retention"][k] for r in p["rows"]]
        changes[k]=dict(spike_changed=sum(r["total"]-r["spike_exact"] for r in rr),
                        mesh_changed=sum(r["total"]-r["mesh_exact"] for r in rr))
    good=bool(gates["learned"]["calibrated"] and metrics["learned"]["distinct"]>0
        and changes["learned"]["spike_changed"]>0 and changes["learned"]["mesh_changed"]>0)
    if matched:
        good=bool(good and stats["active_physical_slots"]>0
            and gates["learned"]["gain"]>max(gates[k]["gain"] for k in ARMS[2:])+1e-12)
    return p,dict(passed=good,gates=gates,metrics=metrics,changes=changes,manifold=stats),features

def exact_prior(p,groups):
    entries=[]
    for ix in range(groups):
        rr=[r["retention"]["learned"] for r in p["rows"] if r["group"]==ix]
        if not rr:raise RuntimeError("prior group missing")
        d={k:sum(r[k] for r in rr) for k in ("spike_exact","mesh_exact","total","old_distinct_pairs")}
        d["exact_nonempty"]=bool(d["total"]>0 and d["old_distinct_pairs"]>0 and d["spike_exact"]==d["mesh_exact"]==d["total"])
        entries.append(d)
    return all(r["exact_nonempty"] for r in entries),entries

def reload_states(states):
    copies=[Stable.from_state(json.loads(json.dumps(s.state(),allow_nan=False))) for s in states]
    if any(a.digest()!=b.digest() for a,b in zip(states,copies,strict=True)):
        raise RuntimeError("persisted local receptor mismatch")
    return copies

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    panels=[];stages=[];admitted=[];snapshots={};started=time.perf_counter()
    try:
        if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):
            raise ValueError("empty branch")
        q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
        states=[Stable(neurons) for _ in range(columns)]
        for i,name in enumerate(NAMES):
            before=[s.digest() for s in states]
            r=dict(stage=name,before=before,after=before,accepted=False,cal=None,confirm=None,solo=None,
                prior=None,held=None,reason="no_feasible_credit")
            stages.append(r)
            with manifold_scope(capture=True):
                fit,pairs,ff=panel(q,src,seed,w,mw,"agn10-fit"+name,FIT[i],FP,dict(base=states),"base",collect=True)
            panels.append(fit)
            trained=[acquire_zone(pairs,z,s) for z,s in enumerate(states)]
            atoms,ev=zip(*trained,strict=True);norm=float(np.sqrt(sum(a.receiver.norm**2 for a in atoms)))
            r.update(evidence=ev,proposal_norm=norm,proposed_rank=sum(a.receiver.rank for a in atoms),joint=None)
            if norm<=1e-12:
                print(name,"no feasible credit",flush=True);continue
            joint=joint_screen(pairs,states,atoms);r["joint"]=joint;del pairs
            if not joint["passed"]:
                r["reason"]="joint_fit_rejected";print(name,"joint FIT rejected",joint,flush=True);continue
            specs=dict(base=states)
            for k in ARMS[1:]:
                specs[k]=[Candidate(s,Atom(permute_delta(a.receiver,seed+100*i+z),a.risk) if k=="shuffled" else a,k)
                          for z,(s,a) in enumerate(zip(states,atoms,strict=True))]
            p,cal,cf=evaluate(q,src,seed,w,mw,"agn10-cal"+name,[CAL[i]],CP,specs,matched=True,collect=True)
            panels.append(p);r.update(cal=cal,reason="cal_rejected")
            if not cal["passed"]:continue
            p,con,cnf=evaluate(q,src,seed,w,mw,"agn10-confirm"+name,CONFIRM[i],CONF_PHASE,specs,matched=True,collect=True)
            panels.append(p);r.update(confirm=con,reason="confirm_rejected")
            if not con["passed"]:continue
            # A bounded, append-only witness contains actual delivered
            # features from admitted FIT/CAL/confirm, never HELD.
            ws=[s.witness.extend(a+b+c) for s,a,b,c in zip(states,ff,cf,cnf,strict=True)]
            r["witness"]=[dict(rank=x.rank,capacity_ok=ok,error=err) for x,ok,err in ws]
            if not all(ok for _,ok,_ in ws):
                r["reason"]="witness_capacity";continue
            proposed=reload_states([s.append(a,x) for s,a,(x,_,_) in zip(states,atoms,ws,strict=True)])
            solo=dict(base=states,learned=proposed)
            p,sol,_=evaluate(q,src,seed,w,mw,"agn10-solo"+name,[CAL[i]],SOLO_PHASE,solo)
            panels.append(p);r.update(solo=sol,reason="standalone_rejected")
            if not sol["passed"]:continue
            if admitted:
                p,_,_=evaluate(q,src,seed,w,mw,"agn10-prior"+name,[CAL[j] for j in admitted],RP,solo)
                panels.append(p);ok,prior=exact_prior(p,len(admitted));r["prior"]=prior
                if not ok:r["reason"]="old_skill_replay_rejected";continue
            # Atomic promotion of experimental local receptor memory, ONLY
            # after independent CAL, confirm, solo and prior replay.
            old=states;states=proposed;admitted.append(i);snapshots[i]=states
            r.update(accepted=True,reason="accepted_local_atom",after=[s.digest() for s in states])
            p,held,_=evaluate(q,src,seed,w,mw,"agn10-held"+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],HP,
                             dict(base=old,learned=states))
            panels.append(p);r["held"]=held
            # HELD does not alter any local committed state or select a map.
            if [s.digest() for s in states]!=r["after"]:raise RuntimeError("HELD wrote receptor")
        retention=[]
        for j in admitted[:-1]:
            p,_,_=evaluate(q,src,seed,w,mw,"agn10-final-retention"+NAMES[j],[HELD[j]],HP,
                           dict(base=snapshots[j],learned=states))
            panels.append(p);ok,rr=exact_prior(p,1)
            retention.append(dict(stage=NAMES[j],exact_nonempty=ok,prior_held_passed=stages[j]["held"]["passed"],groups=rr))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("native rollback")
        checks=[c for p in panels for r in p["rows"] for c in r["checks"]]
        return dict(version="AGN10-adaptive-manifold-v1",seed=seed,columns=columns,neurons=neurons,
          actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),actual_ticks=sum(p["ticks"] for p in panels),
          checks={k:sum(c[k] for c in checks) for k in checks[0]},
          realized_margin_slots=sum(p["predictor_slots"] for p in panels),
          max_realized_margin_error=max(p["max_realized_margin_error"] for p in panels),
          stages=stages,panels=panels,rollback=True,admitted_updates=len(admitted),
          native_weight_writes=0,final_retention=retention,final_state=[s.state() for s in states],
          final_digest=[s.digest() for s in states],memory_bytes=sum(s.nbytes for s in states),
          elapsed_seconds=time.perf_counter()-started)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,required=True)
    p.add_argument("--neurons",type=int,required=True);p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA missing")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print({k:v for k,v in r.items() if k not in ("stages","panels","final_state","final_digest")},flush=True)
