"""Opt-in real Flat trajectories: no reset between successive physical ticks."""
import argparse,json,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import receiver_adapter as ra
from wide_source import WideSource
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,CONTACT_BUDGET,DOSE_FRACTION
from source_panel import FIT as HISTORY
from mesh_trajectory import mesh_weights
from native_scope import scoped
from native_campaign import keys,field_for,common_noise,summarize,compare_retention,aggregate
from plasticity import context_retention
from agn2_native.phys_trace import observe_actual
from native_consolidation import FIT,CAL,HELD,NAMES,FP,CP,HP,RP
from native_distribution import CONFIRM,CONF_PHASE
from homeostatic_gate import arm_gate
from agn10b_native import certificate,vec
from agn10b_transport import Stable
from agn10b_credit import joint_screen
from agn10c_temporal import Episode,pack,Spec,frozen_kernel,ARMS,HORIZON,ACTION_TICKS,DOSE
from agn10c_credit import acquire,specs_for

# Fixed horizon, session dose, test phases before observing any outcomes.
SOLO_PHASE=(6,16,37,71)
VERSION="AGN10C-temporal-causal-v1"

def carry_kernel(pre,g):
    """Native antecedent-derived frozen local D,V transition.
    Other conductances/gates/thresholds held fixed. No native step called.
    """
    s,c,m=pre.base.state,pre.base.cfg,pre.base.mods;b=pre.base
    g=torch.as_tensor(np.asarray(g,np.float32).reshape(s["v_s"].shape),device=s["v_s"].device)
    dt=c["dt"];cm=c["c_m"];gd=c["g_d"];ga=c["g_a"];gl=c["g_l"]
    amp=(b.g_ampa+g).clamp(min=0.);rec=b.g_rec
    if b.external:amp=amp*float(m["a1_gain"]);rec=rec*float(m["a1_gain"])
    bg=float(m.get("scco_basal_gain",1.));amp=amp*bg;rec=rec*bg
    ff=(amp+rec*.5).clamp(min=0.)*float(m.get("p_rel",1.))
    G=gl+gd+ff;di=(gl*c["e_l"]+gd*s["v_s"]+ff*c["e_exc"])/G.clamp(min=1e-6)
    tau=torch.where(di>s["v_d"],torch.full_like(di,min(b.rise_cap,c["tau_d"])),torch.full_like(di,c["tau_d"]))
    qd=torch.exp(-dt/((cm*tau)/G.clamp(min=1e-6)))
    dn=di+(s["v_d"]-di)*qd;ok=(dn>-100.)&(dn<40.)
    kd=(1-qd)*gd/G.clamp(min=1e-6)*ok;qd=qd*ok
    # Same frozen somatic conductance as capture_expected.
    gaba=float(m.get("gaba_tonic",1.));ach=float(m.get("ach",.5));hist=float(m.get("histamine",0.))
    inh=b.g_gaba.clamp(min=0.)*gaba*(1.+c["allo_gain"]*s["allo"])
    met=b.met_gain*(c["k_atp"]*(1.-s["energy"])**2+c["k_girk"]*s["ado_i"])
    mi=torch.sigmoid((s["v_s"]+45.)/8.);mg=s["m_gate"]+(mi-s["m_gate"])*min(dt/80.,1.)
    mb=s["m_baseline"]+(mg-s["m_baseline"])*min(dt/400.,1.)
    gm=.08*(1./(1.+ach/.5))*(mg-mb).clamp(min=0.)
    ah=m.get("ahp_block");h1=hist/(hist+.4) if ah is None or float(ah)<=.65 else float(ah)
    bk=max(1.,max(1.,float(m.get("rate_ceiling",1.))-.30))
    gt=(gl+gd+ga+inh+met+gm+.08*s["ca"]*(1.-h1)*bk).clamp(min=1e-6)
    qs=torch.exp(-dt/(cm/gt));h=pre.gamma*gd
    return frozen_kernel(vec(qd),vec(qs),vec(kd),vec(h),HORIZON)

@contextmanager
def trajectory_scope(ep,arm):
    old_pack,old_dist=ra.receiver_pack,ra.distribution
    pending=None;charts={};step=-1
    def advance(i):
        nonlocal step
        if i!=step+1 or pending is not None or charts:raise RuntimeError("step order")
        step=i
    def dist(pre,g):
        nonlocal pending
        pending=(pre,g);return old_dist(pre,g)
    def packed(g,alpha,branch,ff,contacts,weights,maps):
        nonlocal pending
        if pending is None:raise RuntimeError("missing antecedent")
        pre,t=pending;pending=None
        # Adapter presents the exact one current zone spec; locate by object
        # identity in the explicit per-zone table. Native zones can re-route.
        spec=maps[arm];z=lookup[id(spec)]
        memo={}
        def evaluate(y,pre=pre,t=t,memo=memo):
            a=np.asarray(y,dtype=np.float32).reshape(t.shape);k=a.tobytes()
            if k not in memo:
                x=torch.as_tensor(a,dtype=t.dtype,device=t.device);m,j=ra.predict(pre.base,x)
                if len(memo)>=8:memo.pop(next(iter(memo)))
                memo[k]=(vec(m+pre.gamma*(pre.old_noise*pre.retention)),vec(j))
            return memo[k]
        def expected(y):return evaluate(y)[0]
        def derivative(y):return evaluate(y)[1]
        s=pre.base.state
        budget=float(np.mean(np.clip(vec(s["energy"]),0,1)*(1-np.clip(vec(s["ado_i"]),0,1))))
        opened=vec(pre.base.open_mask).astype(bool);sd=vec(pre.gamma.abs()*pre.innovation);cert=certificate(pre)
        y,a,d,ch=pack(g,alpha,branch,ff,contacts,weights,opened,cert,sd,budget,expected,derivative,ep,z,step,
                       lambda y:carry_kernel(pre,y))
        ch["residual_norm"]={arm:ch["residual_norm"].get("arm",0.)}
        charts[z]=ch
        return {arm:y},a,{arm:d},ch
    lookup={id(s):z for z,s in enumerate(ep.specs)}
    if len(lookup)!=len(ep.specs):raise ValueError("unique per-zone specs")
    def finish(events):
        if set(charts)!=set(events):raise RuntimeError("actual route mismatch")
        for z,r in events.items():
            ch=charts[z];p=ch["point"]
            r.update(point=p,kernel=ch["kernel"])
            if p is not None:
                # The actual innovation is read AFTER this tick and only
                # retained for FIT; it cannot change the pending action.
                off=r["margin"]-p.expected(ch["actual_g"])
                r["realized"]=lambda y,p=p,off=off:p.expected(y)+off
        ep.settle(events);charts.clear()
    ra.receiver_pack=packed;ra.distribution=dist
    try:yield advance,charts,finish
    finally:ra.receiver_pack=old_pack;ra.distribution=old_dist

def fork(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
    ep=Episode(specs[arm]);records=[]
    # Snapshot admission itself installs read-only wrappers; compare the
    # anchor at the same outer transaction depth, before entering.
    if phase_digest(q)!=anchor:raise RuntimeError("fork start drift")
    with q.evaluation_context(strict_content=True):
        a=ra.ReceiverAdapter(q,mode="typed",seed=seed+2000,arm=arm,specs={arm:specs[arm]},
                        contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
        start=int(q.chemistry.tick)
        with trajectory_scope(ep,arm) as (advance,charts,finish):
            with scoped(q,field,"portable_both") as receipt:
                for step in range(HORIZON):
                    advance(step)
                    with observe_actual(q) as diag:r=_actual_tick(q,src,k,"typed",a,learn=False)
                    t=r["tick"]
                    if t!=start+step+1 or r["tick_start"]!=t-1 or a.mesh["tick"]!=t:
                        raise RuntimeError("non-consecutive physical trajectory")
                    draws={z:receipt[(t,z)] for z in r["active_experts"]}
                    if not draws or set(draws)!={z for clock,z in receipt if clock==t} or any(v["background_uniform"] is None or "ou_innovation" not in v for v in draws.values()):
                        raise RuntimeError("noise coverage")
                    errors=a.verify_actual(r,diag);events=a.events(r,diag)
                    compact={}
                    for z,e in events.items():
                        obs=diag[(t,z)];g=np.asarray(obs["g_tree"]).reshape(-1).copy();ch=charts[z]
                        ch["actual_g"]=g
                        if ch["point"] is not None:
                            if not np.array_equal(g,ch["point"].physical(ch["point"].direction)):raise RuntimeError("unconsumed temporal action")
                            accumulated=sum(x["dose"] for x in ch["reports"])
                            if step>=ACTION_TICKS and accumulated:raise RuntimeError("release intervention")
                            actual=float(np.linalg.norm(g.astype(float)-ch["local_base"]))
                            if actual>accumulated+3e-6:raise RuntimeError("unreceipted dose")
                        e["vd"]=np.asarray(obs["vd"]).reshape(-1).copy()
                        compact[z]=dict(margin=e["margin"].copy(),spikes=e["spikes"].copy(),
                            open=e["open"].copy(),feature=e["feature"].copy(),
                            vd=np.asarray(obs["vd"]).reshape(-1).copy(),sd=e["sd"].copy())
                    finish(events)
                    records.append(dict(row=r,draws=draws,mesh=a.mesh,errors=errors,
                                        events=events if collect else compact))
        if int(q.chemistry.tick)!=start+HORIZON:raise RuntimeError("trajectory clock")
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError("trajectory rollback")
    return records,ep.summary()

def direction_audit(base,other,atoms):
    out=dict(toward=0,away=0,equal=0,target_crossings=0,opposing_crossings=0,
             target_eligible=0,vd_toward=0,vd_away=0,relative_toward=0,relative_away=0,relative_equal=0)
    for z,a in base["events"].items():
        if z not in other["events"]:continue
        b=other["events"][z];q=atoms[z].receiver.respond(a["feature"])
        valid=(abs(q)>max(1e-10,.05*np.max(abs(q),initial=0.)))&a["open"]&b["open"]
        d=np.sign(q)*(b["margin"]-a["margin"]);v=np.sign(q)*(b.get("vd",a.get("vd",0))-a.get("vd",0))
        out["toward"]+=int((valid&(d>2e-6)).sum());out["away"]+=int((valid&(d<-2e-6)).sum());out["equal"]+=int((valid&(abs(d)<=2e-6)).sum())
        out["vd_toward"]+=int((valid&(v>2e-6)).sum());out["vd_away"]+=int((valid&(v<-2e-6)).sum())
        bit=np.sign(q)*((b["spikes"]!=0).astype(int)-(a["spikes"]!=0).astype(int))
        out["target_crossings"]+=int((valid&(bit>0)).sum());out["opposing_crossings"]+=int((valid&(bit<0)).sum())
        out["target_eligible"]+=int(valid.sum())
    return out

def relative_audit(base,other,atoms):
    out=dict(relative_toward=0,relative_away=0,relative_equal=0)
    for i,j in ((0,1),(2,3)):
        aa,bb=base[i]["events"],base[j]["events"]
        xx,yy=other[i]["events"],other[j]["events"]
        for z in set(aa)&set(bb)&set(xx)&set(yy):
            a,b,u,v=(x[z] for x in (aa,bb,xx,yy))
            q=atoms[z].receiver.respond(a["feature"])-atoms[z].receiver.respond(b["feature"])
            aw=np.sqrt(a["sd"]**2+.025**2);bw=np.sqrt(b["sd"]**2+.025**2)
            before=a["margin"]/aw-b["margin"]/bw
            after=u["margin"]/aw-v["margin"]/bw
            valid=(abs(q)>max(1e-10,.05*np.max(abs(q),initial=0.)))&(np.sign(q)*before>2e-6)&a["open"]&b["open"]&u["open"]&v["open"]
            d=np.sign(q)*(after-before)
            out["relative_toward"]+=int((valid&(d>2e-6)).sum())
            out["relative_away"]+=int((valid&(d<-2e-6)).sum())
            out["relative_equal"]+=int((valid&(abs(d)<=2e-6)).sum())
    return out

def matching(a,b):
    # First tick exact shared state; after path divergence native routes,
    # inputs and chemistry may differ legitimately. Never force equality.
    if a["row"]["tick"]!=b["row"]["tick"] or a["row"]["sensory_sha"]!=b["row"]["sensory_sha"]:raise RuntimeError("unmatched trajectory cue/time")
    c,m=common_noise(a,b)
    return c,m,len(set(a["draws"])^set(b["draws"]))

def panel(q,src,seed,w,mw,stage,groups,phases,specs,atoms=None,collect=False):
    initial=_checkpoint(q);history=0;ticks=0;pairs=[];rows=[];sessions=[]
    zones=q.moe_cortex.n_columns;n=q.moe_cortex.neurons_per_column
    features=[[] for _ in range(zones)];errors=[];arms=tuple(specs);hist=field_for(seed,"agn8-history",0,0)
    checks=dict(common_noise=0,background_equal=0,route_divergence=0,first_matched=0)
    with q.evaluation_context(strict_content=True):
        for ph in phases:
            with scoped(q,hist,"portable_both") as rr:
                while history<ph:
                    r=_actual_tick(q,src,HISTORY[history%len(HISTORY)],"stock");history+=1;ticks+=1
                    if any((r["tick"],z) not in rr for z in r["active_experts"]):raise RuntimeError("history stochastic coverage")
            anchor=phase_digest(q)
            for gi,group in enumerate(groups):
                f=field_for(seed,"agn8-"+stage,ph,gi);cases={a:[] for a in arms};costs={a:[] for a in arms}
                for key in keys(group):
                    for a in arms:
                        path,cost=fork(q,src,key,seed,anchor,w,f,a,specs,collect and a=="base")
                        ticks+=HORIZON;cases[a].append(path);costs[a].append(cost)
                        errors.extend(e for t in path for e in t["errors"])
                sessions.append(dict(phase=ph,group=gi,costs=costs))
                for step in range(HORIZON):
                    c={a:[x[step] for x in cases[a]] for a in arms};metrics={};spikes={};audit={}
                    for i in range(4):
                        ref=c["base"][i]
                        for a in arms[1:]:
                            u,v,d=matching(ref,c[a][i]);checks["common_noise"]+=u;checks["background_equal"]+=v;checks["route_divergence"]+=d
                            if step==0:
                                if d:raise RuntimeError("first route changed")
                                for x,y in zip(ref["row"]["branches"],c[a][i]["row"]["branches"],strict=True):
                                    for k in ("zone","source","afferent_sha","delivered","tree_before_tangent","tangent_angle"):
                                        if x[k]!=y[k]:raise RuntimeError("first antecedent drift "+k)
                                    checks["first_matched"]+=1
                    for a,path in c.items():
                        for j in (0,2):
                            if path[j]["row"]["sensory_sha"]!=path[j+1]["row"]["sensory_sha"]:raise RuntimeError("role-swap sensory")
                            common_noise(path[j],path[j+1],same_route=step==0)
                        for j,k in ((0,2),(1,3)):common_noise(path[j],path[k])
                        metrics[a],spikes[a]=summarize(path,zones,n)
                        if atoms is not None and a!="base":
                            sub=[direction_audit(x,y,atoms) for x,y in zip(c["base"],path,strict=True)]
                            audit[a]={k:sum(r[k] for r in sub) for k in sub[0]} | relative_audit(c["base"],path,atoms)
                        if collect and a=="base":
                            for t in path:
                                for z,e in t["events"].items():features[z].append(e["feature"])
                            for j in (0,2):
                                x,y=path[j]["events"],path[j+1]["events"]
                                pairs.append(dict(phase=ph,step=step,zones={z:(x[z],y[z]) for z in set(x)&set(y)}))
                    # Preserve both old role and context signs at every time.
                    guard={}
                    for a,s in spikes.items():
                        base=spikes["base"].astype(int);new=s.astype(int)
                        old=np.stack([base[0]-base[1],base[2]-base[3]]);now=np.stack([new[0]-new[1],new[2]-new[3]])
                        guard[a]=dict(role_available=int((old!=0).sum()),role_lost=int(((old!=0)&(old!=now)).sum()))
                    rows.append(dict(phase=ph,group=gi,step=step,metrics=metrics,audit=audit,role_guard=guard,
                        context_retention={a:context_retention(spikes["base"],s) for a,s in spikes.items()},
                        retention={a:compare_retention(c["base"],x) for a,x in c.items()}))
    if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("panel rollback")
    if ticks!=history+len(rows)*4*len(arms):raise RuntimeError("tick denominator")
    print(stage,seed,"actual",ticks,"margin error",max(errors),flush=True)
    return dict(stage=stage,ticks=ticks,history=history,rows=rows,sessions=sessions,checks=checks,
                predictor_slots=len(errors),max_realized_margin_error=max(errors)),pairs,features

def dose_report(p):
    arms=tuple(p["rows"][0]["metrics"])
    out={a:dict(spent=0.,cap=0.,active=0,one_tick_reachable=0,temporal_reachable=0,trace_active=0,
                pullback=0,metric=0,peak_factor=1.,max_constraint_error=0.,unconsumed=0.,reasons={}) for a in arms}
    matched={a:dict(exact=0,temporal_no_more=0,compared=0,active_comparable=0) for a in arms if a not in ("base","temporal")}
    for s in p["sessions"]:
        for a,items in s["costs"].items():
            b=out[a]
            for x in items:
                b["spent"]+=x["total_dose"];b["cap"]+=x["offered_cap"]
                b["unconsumed"]+=x["offered_cap"]-x["total_dose"]
                for r in x["actions"]:
                    b["active"]+=int(r["dose"]>1e-10)
                    for k in ("one_tick_reachable","temporal_reachable","trace_active"):b[k]+=r[k]
                    for k in ("pullback","metric"):b[k]+=int(r["solver"]==k)
                    for k in ("peak_factor","max_constraint_error"):b[k]=max(b[k],r[k])
                    b["reasons"][r["reason"]]=b["reasons"].get(r["reason"],0)+1
        if "temporal" in arms:
            for a,b in matched.items():
                for x,y in zip(s["costs"]["temporal"],s["costs"][a],strict=True):
                    if abs(x["offered_cap"]-y["offered_cap"])>1e-12:raise RuntimeError("unequal offered budget")
                    i,j=x["total_dose"],y["total_dose"];b["compared"]+=1
                    if i>1e-8 or j>1e-8:
                        b["active_comparable"]+=int(i>1e-8 and j>1e-8)
                        b["exact"]+=int(abs(i-j)<=3e-6 and min(i,j)>1e-8)
                        b["temporal_no_more"]+=int(i<=j+3e-6 and min(i,j)>1e-8)
    return dict(arms=out,matched=matched)

def evaluate(p,matched):
    arms=tuple(p["rows"][0]["metrics"]);gates={k:arm_gate(p,k) for k in arms if k!="base"}
    m=aggregate(p);dose=dose_report(p);changes={};audit={}
    for k in gates:
        rr=[r["retention"][k] for r in p["rows"]]
        release=[r["retention"][k] for r in p["rows"] if r["step"]>=ACTION_TICKS]
        changes[k]=dict(spike_changed=sum(r["total"]-r["spike_exact"] for r in rr),
            mesh_changed=sum(r["total"]-r["mesh_exact"] for r in rr),
            release_spike_changed=sum(r["total"]-r["spike_exact"] for r in release),
            release_mesh_changed=sum(r["total"]-r["mesh_exact"] for r in release),
            role_lost=sum(r["role_guard"][k]["role_lost"] for r in p["rows"]))
        parts=[r["audit"].get(k,{}) for r in p["rows"]]
        audit[k]={name:sum(x.get(name,0) for x in parts) for name in parts[0]}
    k="temporal";c=changes[k];g=gates[k]
    good=bool(g["calibrated"] and m[k]["distinct"]>0 and c["spike_changed"]>0 and c["mesh_changed"]>0 and c["role_lost"]==0 and dose["arms"][k]["active"]>0)
    # Same predeclared cap always. Exact consumption after divergent
    # states is measured separately; cannot require identical live state.
    # An admission also needs an active comparator with >= actual total
    # dose, so greater expenditure alone cannot qualify this measurement.
    controls=[a for a in arms if a not in ("base","temporal","pullback")]
    comparable=[a for a in controls if dose["matched"][a]["active_comparable"]>0 and dose["arms"][a]["spent"]+3e-6>=dose["arms"][k]["spent"]]
    if matched:
        good=bool(good and comparable and g["gain"]>max(gates[a]["gain"] for a in controls)+1e-12 and
                  g["gain"]+1e-12>=gates["pullback"]["gain"])
    return dict(passed=good,gates=gates,metrics=m,changes=changes,audit=audit,dose=dose,comparable=comparable)

def prior_exact(p,groups):
    result=[]
    for i in range(groups):
        rr=[r["retention"]["temporal"] for r in p["rows"] if r["group"]==i]
        x={k:sum(r[k] for r in rr) for k in ("spike_exact","mesh_exact","total","old_distinct_pairs")}
        x["exact_nonempty"]=bool(x["total"]>0 and x["old_distinct_pairs"]>0 and x["spike_exact"]==x["mesh_exact"]==x["total"])
        result.append(x)
    return all(r["exact_nonempty"] for r in result),result

def run(seed,root,columns,neurons,device):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    opened=time.perf_counter();panels=[];stages=[];admitted=[];snapshots={}
    try:
        if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):raise ValueError("empty physical branch")
        q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
        states=[Stable(neurons) for _ in range(columns)]
        for i,name in enumerate(NAMES):
            before=[s.digest() for s in states]
            r=dict(stage=name,before=before,after=before,accepted=False,cal=None,confirm=None,solo=None,prior=None,held=None,reason="no_feasible_credit")
            stages.append(r)
            p,pairs,ff=panel(q,src,seed,w,mw,"agn10-fit"+name,FIT[i],FP,dict(base=[Spec(s) for s in states]),collect=True)
            panels.append(p);atoms,anchors,legacy,evidence=acquire(pairs,states)
            norm=float(np.sqrt(sum(a.receiver.norm**2 for a in atoms)))
            r.update(evidence=evidence,proposal_norm=norm,anchor_norm=float(np.sqrt(sum(a.receiver.norm**2 for a in anchors))),joint_anchor=None)
            if norm<=1e-12:del pairs;continue
            # Single-tick joint FIT remains an explicit diagnostic; a new
            # temporal candidate must pass *physical* CAL+confirm instead.
            r["joint_anchor"]=joint_screen([x for x in pairs if x["step"]==0],states,anchors,legacy,seed+100*i)
            del pairs
            specs=specs_for(states,atoms,seed+100*i)
            p,_,cf=panel(q,src,seed,w,mw,"agn10-cal"+name,[CAL[i]],CP,specs,atoms,collect=True)
            panels.append(p);cal=evaluate(p,True);r.update(cal=cal,reason="cal_rejected")
            print(name,"CAL",cal["passed"],"dose",cal["dose"]["arms"]["temporal"]["spent"],"gain",cal["gates"]["temporal"]["gain"],flush=True)
            if not cal["passed"]:continue
            p,_,cnf=panel(q,src,seed,w,mw,"agn10c-confirm"+name,CONFIRM[i],CONF_PHASE,specs,atoms,collect=True)
            panels.append(p);con=evaluate(p,True);r.update(confirm=con,reason="confirm_rejected")
            if not con["passed"]:continue
            ws=[s.witness.extend(a+b+c) for s,a,b,c in zip(states,ff,cf,cnf,strict=True)]
            r["witness"]=[dict(rank=x.rank,capacity_ok=ok,error=err) for x,ok,err in ws]
            if not all(ok for _,ok,_ in ws):r["reason"]="witness_capacity";continue
            proposed=[s.append(a,x) for s,a,(x,_,_) in zip(states,atoms,ws,strict=True)]
            reloaded=[Stable.from_state(json.loads(json.dumps(s.state(),allow_nan=False))) for s in proposed]
            if [x.digest() for x in proposed]!=[x.digest() for x in reloaded]:raise RuntimeError("memory roundtrip")
            solo=dict(base=[Spec(s) for s in states],temporal=[Spec(s) for s in reloaded])
            p,_,_=panel(q,src,seed,w,mw,"agn10c-solo"+name,[CAL[i]],SOLO_PHASE,solo,atoms)
            panels.append(p);sol=evaluate(p,False);r.update(solo=sol,reason="standalone_rejected")
            if not sol["passed"]:continue
            if admitted:
                p,_,_=panel(q,src,seed,w,mw,"agn10c-prior"+name,[CAL[j] for j in admitted],RP,solo)
                panels.append(p);ok,prior=prior_exact(p,len(admitted));r["prior"]=prior
                if not ok:r["reason"]="prior_rejected";continue
            old=states;states=reloaded;admitted.append(i);snapshots[i]=states
            r.update(accepted=True,reason="accepted_local_atom",after=[s.digest() for s in states])
            p,_,_=panel(q,src,seed,w,mw,"agn10c-held"+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],HP,solo,atoms)
            panels.append(p);r["held"]=evaluate(p,False)
            if [x.digest() for x in states]!=r["after"]:raise RuntimeError("HELD wrote")
        retention=[]
        for j in admitted[:-1]:
            sp=dict(base=[Spec(s) for s in snapshots[j]],temporal=[Spec(s) for s in states])
            p,_,_=panel(q,src,seed,w,mw,"agn10c-final-retention"+NAMES[j],[HELD[j]],HP,sp)
            panels.append(p);ok,details=prior_exact(p,1)
            retention.append(dict(stage=NAMES[j],exact_nonempty=ok,prior_held_passed=stages[j]["held"]["passed"],groups=details))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError("campaign rollback")
        return dict(version=VERSION,seed=seed,columns=columns,neurons=neurons,device=str(q.moe_cortex.columns[0].pyr.noise.device),
            horizon=HORIZON,action_ticks=ACTION_TICKS,dose_cap=DOSE,actual_ticks=sum(p["ticks"] for p in panels),
            realized_margin_slots=sum(p["predictor_slots"] for p in panels),max_realized_margin_error=max(p["max_realized_margin_error"] for p in panels),
            panels=panels,stages=stages,admitted_updates=len(admitted),retention=retention,final_state=[s.state() for s in states],
            final_digest=[s.digest() for s in states],memory_bytes=sum(s.nbytes for s in states),rollback=True,native_weight_writes=0,
            elapsed_seconds=time.perf_counter()-opened)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,required=True)
    p.add_argument("--neurons",type=int,required=True);p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA missing")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print({k:v for k,v in r.items() if k not in ("panels","stages","final_state","final_digest")},flush=True)
