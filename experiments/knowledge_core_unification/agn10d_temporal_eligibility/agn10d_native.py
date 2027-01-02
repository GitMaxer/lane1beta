"""Opt-in native AGN10D campaign using the exact AGN10C physical seam.

The only monkeypatches are scoped to this standalone campaign process and
restored on exceptions. No decoding changes, teacher forcing or stock weight
writes; CAL/HELD cannot change the FIT-only reach estimate.
"""
import argparse,json,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import agn10c_native as native
from agn10c_credit import specs_for as previous_specs
from agn10c_temporal import Spec,DOSE,HORIZON,ACTION_TICKS
from agn10d_eligibility import ARMS,EventEpisode,atom_targets,matched_receipt,MATCH_TOL

VERSION="AGN10D-event-indexed-v1"
MATCH_ARMS=("spread","pulse","no_trace")
MIN_SAMPLES=8
FIT_REACH_PHASES=native.FP[:4]

def specs_for(states,atoms,seed,arms=ARMS):
    result=previous_specs(states,atoms,seed,tuple(a for a in arms if a!="no_trace"))
    if "no_trace" in arms:result["no_trace"]=[Spec(s,a,"temporal") for s,a in zip(states,atoms,strict=True)]
    return result

def cosine(a,b):
    return float(a@b/max(1e-10,np.linalg.norm(a)*np.linalg.norm(b)))

def reach_samples(base,pulse,cost,specs):
    """Physically paired, post-event FIT observations, never a CAL feature.

    Use a single local pulse on a new atom; future points can diverge.
    Only shared open cells with compatible role and sign are eligible.
    The ratio is a conservative empirical scheduling scale, NOT a causal
    identification of an individual compartment's impulse response.
    """
    samples=[]
    for r in cost["actions"]:
        z,step=r["zone"],r["step"];s=specs[z]
        if s.atom is None or r["atom"]!=len(s.stable.atoms) or not r["dose"] or r["peak_factor"]<=1.+1e-6:continue
        if z not in base[step]["events"] or z not in pulse[step]["events"]:continue
        x,y=base[step]["events"][z],pulse[step]["events"][z]
        q=s.atom.receiver.respond(x["feature"]);sg=np.sign(q)
        valid=(abs(q)>max(1e-10,.05*np.max(abs(q),initial=0.)))&x["open"]&y["open"]
        if cosine(x["feature"],y["feature"])<=.80:continue
        first=sg*(y["margin"]-x["margin"])
        valid&=first>4e-5
        peak=first.copy();seen=np.zeros(len(q),bool)
        for t in range(step+1,HORIZON):
            a,b=base[t]["events"].get(z),pulse[t]["events"].get(z)
            if a is None or b is None:continue
            if min(cosine(x["feature"],a["feature"]),cosine(a["feature"],b["feature"]))<=.80:continue
            qq=s.atom.receiver.respond(a["feature"])
            eligible=valid&a["open"]&b["open"]&(q*qq>0)
            peak=np.where(eligible,np.maximum(peak,sg*(b["margin"]-a["margin"])),peak)
            seen|=eligible
        k=valid&seen
        if k.any():
            ratio=(peak[k]/first[k]-1.)/(r["peak_factor"]-1.)
            samples.extend(np.clip(ratio,0.,1.).tolist())
    return samples

def fit_scale(phases):
    train=[x for ph,vals in phases.items() if ph in FIT_REACH_PHASES[:2] for x in vals]
    check=[x for ph,vals in phases.items() if ph in FIT_REACH_PHASES[2:] for x in vals]
    counts={str(p):len(phases.get(p,[])) for p in FIT_REACH_PHASES}
    coverage=all(n>0 for n in counts.values())
    proposed=float(np.quantile(train,.2)) if train else 0.
    valid_fraction=float(np.mean(np.asarray(check)+1e-12>=proposed)) if check else 0.
    ok=coverage and len(train)>=MIN_SAMPLES and len(check)>=MIN_SAMPLES and valid_fraction>=.8
    return dict(scale=proposed if ok else 0.,proposed=proposed,accepted=bool(ok),
        train_cells=len(train),validation_cells=len(check),validation_fraction=valid_fraction,phase_counts=counts,
        training_phases=list(FIT_REACH_PHASES[:2]),validation_phases=list(FIT_REACH_PHASES[2:]))

class Campaign:
    def __init__(self):
        self.scale=1.;self.stable_scales=[];self.calibrating=False;self.samples={}
        self.last_base=None;self.last_candidate=None;self.targets=None;self.arm="base"
    @contextmanager
    def scope(self):
        old_fork,old_episode=native.fork,native.Episode
        def factory(specs):return EventEpisode(specs,self.arm,self.targets,self.scale,self.stable_scales)
        def wrapper(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
            self.arm=arm;self.targets=None
            if arm!="base" and arm!="temporal" and not self.calibrating:
                if self.last_candidate is None or self.last_candidate[0]!=(anchor,k):raise RuntimeError("unmatched control predecessor")
                self.targets=atom_targets(self.last_candidate[1])
            try:path,cost=old_fork(q,src,k,seed,anchor,w,field,arm,specs,collect)
            finally:self.targets=None
            if arm=="base":
                self.last_base=(anchor,k,path);self.last_candidate=None
            elif arm=="temporal":self.last_candidate=((anchor,k),cost)
            elif self.calibrating and arm=="pulse":
                if self.last_base is None or self.last_base[:2]!=(anchor,k):raise RuntimeError("unmatched FIT pulse")
                # The exact phase is the stock physical history tick relative
                # to initial chemistry, not a row index or a CAL phase.
                vals=reach_samples(self.last_base[2],path,cost,specs[arm])
                self.samples.setdefault(self.phase,[]).extend(vals)
            return path,cost
        native.Episode=factory;native.fork=wrapper
        try:yield self
        finally:
            native.Episode=old_episode;native.fork=old_fork
            self.last_base=self.last_candidate=None
    def fit(self,q,src,seed,w,mw,name,group,states,atoms):
        self.calibrating=True;self.scale=1.;self.samples={};panels=[]
        # Single phase per panel permits exact bookkeeping while history
        # and fork rollback are shared. Each independent phase is reset to
        # the same initial physical state by the parent panel.
        try:
            for ph in FIT_REACH_PHASES:
                self.phase=ph
                p,_,_=native.panel(q,src,seed,w,mw,"agn10d-fit-pulse"+name,[group],[ph],
                    specs_for(states,atoms,seed,("base","pulse")),atoms)
                panels.append(p)
        finally:self.calibrating=False
        fit=fit_scale(self.samples);self.scale=fit["scale"]
        self.last_base=self.last_candidate=None;self.samples={}
        return panels,fit

def paired_doses(p):
    arms=tuple(p["rows"][0]["metrics"])
    controls=[a for a in arms if a not in ("base","temporal")]
    totals={a:dict(pairs=0,positive=0,exact_positive=0,exact_all=0,max_atom_error=0.,max_total_error=0.) for a in controls}
    complete=[];active=0
    for s in p["sessions"]:
        all_exact=bool(controls);any_positive=False
        for i,ref in enumerate(s["costs"]["temporal"]):
            any_positive|=ref["total_dose"]>MATCH_TOL
            for arm in controls:
                d=matched_receipt(ref,s["costs"][arm][i]);a=totals[arm]
                a["pairs"]+=1;a["positive"]+=int(d["positive"])
                a["exact_positive"]+=int(d["exact"] and d["positive"])
                a["exact_all"]+=int(d["exact"])
                a["max_atom_error"]=max(a["max_atom_error"],d["max_atom_error"])
                a["max_total_error"]=max(a["max_total_error"],d["total_error"])
                if arm in MATCH_ARMS:all_exact&=d["exact"]
        active+=int(any_positive)
        if all_exact and any_positive:complete.append((s["phase"],s["group"]))
    rows=[r for r in p["rows"] if (r["phase"],r["group"]) in complete]
    gains={a:float(np.mean([r["metrics"][a]["mean_score"]-r["metrics"]["base"]["mean_score"] for r in rows]))
           for a in arms[1:]} if rows else {}
    return dict(arms=totals,active_groups=active,matched_groups=len(complete),
                phases=len({ph for ph,_ in complete}),matched_subset_gain=gains,
                all_critical_pairs_matched=bool(active and all(a in totals and totals[a]["exact_all"]==totals[a]["pairs"] for a in MATCH_ARMS)))

def evaluate(p,matched):
    result=native.evaluate(p,matched)
    if matched:
        report=paired_doses(p);result["actual_dose_match"]=report
        # Retain ALL old full-cohort criteria, also require exact per-fork,
        # per-atom consumption in strong controls. No selecting CAL subset.
        result["passed"]=bool(result["passed"] and report["all_critical_pairs_matched"] and report["phases"]>=2)
    return result

def run(seed,root,columns,neurons,device):
    q=native.scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    opened=time.perf_counter();panels=[];stages=[];admitted=[];snapshots={}
    campaign=Campaign()
    try:
        if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):raise ValueError("empty physical branch")
        q.to(device);src=native.WideSource(q,seed,root);initial=native._checkpoint(q);w=native._native_sha(q);mw=native.mesh_weights(q)
        states=[native.Stable(neurons) for _ in range(columns)]
        with campaign.scope():
            for i,name in enumerate(native.NAMES):
                before=[s.digest() for s in states]
                r=dict(stage=name,before=before,after=before,accepted=False,cal=None,confirm=None,solo=None,prior=None,held=None,reason="no_feasible_credit",reach_fit=None)
                stages.append(r)
                p,pairs,ff=native.panel(q,src,seed,w,mw,"agn10-fit"+name,native.FIT[i],native.FP,dict(base=[Spec(s) for s in states]),collect=True)
                panels.append(p);atoms,anchors,legacy,evidence=native.acquire(pairs,states)
                norm=float(np.sqrt(sum(a.receiver.norm**2 for a in atoms)))
                r.update(evidence=evidence,proposal_norm=norm,anchor_norm=float(np.sqrt(sum(a.receiver.norm**2 for a in anchors))),joint_anchor=None)
                if norm<=1e-12:del pairs;continue
                r["joint_anchor"]=native.joint_screen([x for x in pairs if x["step"]==0],states,anchors,legacy,seed+100*i)
                del pairs
                pp,fit=campaign.fit(q,src,seed,w,mw,name,native.FIT[i][0],states,atoms)
                panels.extend(pp);r["reach_fit"]=fit
                print(name,"FIT reach",fit,flush=True)
                specs=specs_for(states,atoms,seed+100*i)
                p,_,cf=native.panel(q,src,seed,w,mw,"agn10-cal"+name,[native.CAL[i]],native.CP,specs,atoms,collect=True)
                panels.append(p);cal=evaluate(p,True);r.update(cal=cal,reason="cal_rejected")
                print(name,"CAL",cal["passed"],"dose",cal["dose"]["arms"]["temporal"]["spent"],"gain",cal["gates"]["temporal"]["gain"],"matched",cal["actual_dose_match"]["matched_groups"],flush=True)
                if not cal["passed"]:continue
                p,_,cnf=native.panel(q,src,seed,w,mw,"agn10c-confirm"+name,native.CONFIRM[i],native.CONF_PHASE,specs,atoms,collect=True)
                panels.append(p);con=evaluate(p,True);r.update(confirm=con,reason="confirm_rejected")
                if not con["passed"]:continue
                ws=[s.witness.extend(a+b+c) for s,a,b,c in zip(states,ff,cf,cnf,strict=True)]
                r["witness"]=[dict(rank=x.rank,capacity_ok=ok,error=err) for x,ok,err in ws]
                if not all(ok for _,ok,_ in ws):r["reason"]="witness_capacity";continue
                proposed=[s.append(a,x) for s,a,(x,_,_) in zip(states,atoms,ws,strict=True)]
                reloaded=[native.Stable.from_state(json.loads(json.dumps(s.state(),allow_nan=False))) for s in proposed]
                if [x.digest() for x in proposed]!=[x.digest() for x in reloaded]:raise RuntimeError("memory roundtrip")
                solo=dict(base=[Spec(s) for s in states],temporal=[Spec(s) for s in reloaded])
                p,_,_=native.panel(q,src,seed,w,mw,"agn10c-solo"+name,[native.CAL[i]],native.SOLO_PHASE,solo,atoms)
                panels.append(p);sol=evaluate(p,False);r.update(solo=sol,reason="standalone_rejected")
                if not sol["passed"]:continue
                if admitted:
                    p,_,_=native.panel(q,src,seed,w,mw,"agn10c-prior"+name,[native.CAL[j] for j in admitted],native.RP,solo)
                    panels.append(p);ok,prior=native.prior_exact(p,len(admitted));r["prior"]=prior
                    if not ok:r["reason"]="prior_rejected";continue
                states=reloaded;admitted.append(i);snapshots[i]=states;campaign.stable_scales.append(campaign.scale)
                r.update(accepted=True,reason="accepted_local_atom",after=[s.digest() for s in states])
                p,_,_=native.panel(q,src,seed,w,mw,"agn10c-held"+name,[native.HELD[i],(native.HELD[i][0],native.HELD[i][1],29,30)],native.HP,solo,atoms)
                panels.append(p);r["held"]=evaluate(p,False)
                if [x.digest() for x in states]!=r["after"]:raise RuntimeError("HELD wrote")
            retention=[]
            for j in admitted[:-1]:
                sp=dict(base=[Spec(s) for s in snapshots[j]],temporal=[Spec(s) for s in states])
                p,_,_=native.panel(q,src,seed,w,mw,"agn10c-final-retention"+native.NAMES[j],[native.HELD[j]],native.HP,sp)
                panels.append(p);ok,details=native.prior_exact(p,1)
                retention.append(dict(stage=native.NAMES[j],exact_nonempty=ok,prior_held_passed=stages[j]["held"]["passed"],groups=details))
        if native._checkpoint(q)!=initial or native._native_sha(q)!=w or native.mesh_weights(q)!=mw:raise RuntimeError("campaign rollback")
        return dict(version=VERSION,seed=seed,columns=columns,neurons=neurons,device=str(q.moe_cortex.columns[0].pyr.noise.device),
            horizon=HORIZON,action_ticks=ACTION_TICKS,dose_cap=DOSE,actual_ticks=sum(p["ticks"] for p in panels),
            realized_margin_slots=sum(p["predictor_slots"] for p in panels),max_realized_margin_error=max(p["max_realized_margin_error"] for p in panels),
            panels=panels,stages=stages,admitted_updates=len(admitted),retention=retention,final_state=[s.state() for s in states],
            final_digest=[s.digest() for s in states],memory_bytes=sum(s.nbytes for s in states),rollback=True,native_weight_writes=0,
            stable_reach_scales=campaign.stable_scales,elapsed_seconds=time.perf_counter()-opened,torch_version=torch.__version__,numpy_version=np.__version__)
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
