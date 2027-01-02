"""Non-learning physical pilot for exact step-locked no-trace control.

Only preregistered seed 19383, skill A, original FIT and CAL phases. Reuse
the qualified AGN10D source/acquisition and separate FIT pulse calibration.
No memory write or promotion is permitted; this is a comparator pilot.
"""
import argparse,json,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import agn10c_native as native
from agn10d_native import Campaign
from agn10c_temporal import Spec,ACTION_TICKS,HORIZON
from agn10d_eligibility import EventEpisode,matched_receipt,MATCH_TOL
from schedule_lock import EventDoseSchedule,locked_no_trace

class LockedEpisode(EventEpisode):
    def __init__(self,specs,schedule,scale):
        if any(s.stable.atoms for s in specs):raise ValueError("pilot excludes prior atoms")
        super().__init__(specs,"no_trace",reach_scale=scale)
        self.schedule=schedule
    def transport(self,p,z,step,kernel):
        s=self.specs[z]
        if s.atom is None:raise ValueError("no candidate")
        self.pending.append((z,p.width,p.opened&p.cert))
        target=self.schedule.target(z,0,step)
        p,r=locked_no_trace(p,s.atom,s.atom.risk,s.atom.role,self.traces[z][0],self.ledgers[z],step,kernel,target,self.scale)
        self.records.append(dict(zone=z,atom=0,step=step,mode="no_trace_locked",**r))
        return p,[r]

@contextmanager
def locked_scope(scale):
    old_episode,old_fork=native.Episode,native.fork
    previous=None;current_arm="base";schedule=None
    def factory(specs):
        return LockedEpisode(specs,schedule,scale) if current_arm=="no_trace_locked" else EventEpisode(specs,current_arm,reach_scale=scale)
    def fork(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
        nonlocal previous,current_arm,schedule
        current_arm=arm;schedule=None
        if arm=="base":previous=None
        if arm=="no_trace_locked":
            if previous is None or previous[0]!=(anchor,k):raise RuntimeError("no exact candidate predecessor")
            schedule=EventDoseSchedule.from_receipt(previous[1])
        path,cost=old_fork(q,src,k,seed,anchor,w,field,arm,specs,collect)
        if arm=="temporal":previous=((anchor,k),cost)
        return path,cost
    native.Episode=factory;native.fork=fork
    try:yield
    finally:native.Episode=old_episode;native.fork=old_fork

def evaluate(p):
    def events(path):return {(x["zone"],x["atom"],x["step"]):x["dose"] for x in path["actions"] if x["dose"]>0}
    out=dict(positive_pairs=0,exact_total_atom=0,exact_step_atom=0,positive_scheduled_events=0,exact_positive_events=0,
        unmatched_positive_events=0,complete_matched_active_groups=0,release_records=0)
    matched_groups=[]
    for s in p["sessions"]:
        all_exact=True;any_positive=False
        for a,b in zip(s["costs"]["temporal"],s["costs"]["no_trace_locked"],strict=True):
            m=matched_receipt(a,b);x,y=events(a),events(b);keys=set(x)|set(y)
            exact=m["exact"] and all(abs(x.get(k,0.)-y.get(k,0.))<=MATCH_TOL for k in keys)
            all_exact&=exact;any_positive|=a["total_dose"]>MATCH_TOL
            if m["positive"]:
                out["positive_pairs"]+=1;out["exact_total_atom"]+=int(m["exact"]);out["exact_step_atom"]+=int(exact)
            out["positive_scheduled_events"]+=sum(v>MATCH_TOL for v in x.values())
            out["exact_positive_events"]+=sum(v>MATCH_TOL and abs(v-y.get(k,0.))<=MATCH_TOL for k,v in x.items())
            out["unmatched_positive_events"]+=sum(v>MATCH_TOL and abs(v-y.get(k,0.))>MATCH_TOL for k,v in x.items())
            for row in b["actions"]:
                assert not row["dose"] or row["step"]<ACTION_TICKS
                if row["step"]>=ACTION_TICKS:out["release_records"]+=1
                assert not row["trace_enabled"] and row["trace_active"]==0
                assert row["dose"]==0 or abs(row["dose"]-row["target_dose"])<=MATCH_TOL
        if all_exact and any_positive:matched_groups.append((s["phase"],s["group"]))
    out["complete_matched_active_groups"]=len(matched_groups)
    rows=[r for r in p["rows"] if (r["phase"],r["group"]) in matched_groups]
    out["matched_subset_difference"]=float(np.mean([r["metrics"]["temporal"]["mean_score"]-r["metrics"]["no_trace_locked"]["mean_score"] for r in rows])) if rows else None
    out["gates"]={a:native.arm_gate(p,a) for a in ("temporal","no_trace_locked")}
    out["costs"]=native.dose_report(p)["arms"]
    out["metrics"]=native.aggregate(p)
    out["role_lost"]={a:sum(r["role_guard"][a]["role_lost"] for r in p["rows"]) for a in ("temporal","no_trace_locked")}
    return out

def run(root):
    seed=19383;q=native.scaled_owner(seed,root,columns=4,neurons=64,stochastic=True)
    opened=time.perf_counter();panels=[]
    try:
        src=native.WideSource(q,seed,root);initial=native._checkpoint(q);w=native._native_sha(q);mw=native.mesh_weights(q)
        states=[native.Stable(64) for _ in range(4)];campaign=Campaign()
        with campaign.scope():
            p,pairs,ff=native.panel(q,src,seed,w,mw,"agn10-fitA",native.FIT[0],native.FP,dict(base=[Spec(s) for s in states]),collect=True)
            panels.append(p);atoms,anchors,legacy,evidence=native.acquire(pairs,states);del pairs,ff
            if not any(a.receiver.rank for a in atoms):raise RuntimeError("no preregistered candidate")
            pp,fit=campaign.fit(q,src,seed,w,mw,"A",native.FIT[0][0],states,atoms);panels.extend(pp)
        specs=dict(base=[Spec(s) for s in states],temporal=[Spec(s,a) for s,a in zip(states,atoms,strict=True)],
            no_trace_locked=[Spec(s,a) for s,a in zip(states,atoms,strict=True)])
        with locked_scope(fit["scale"]):
            p,_,_=native.panel(q,src,seed,w,mw,"agn10-calA",[native.CAL[0]],native.CP,specs,atoms)
        panels.append(p);result=evaluate(p)
        if native._checkpoint(q)!=initial or native._native_sha(q)!=w or native.mesh_weights(q)!=mw:raise RuntimeError("pilot rollback")
        return dict(version="AGN10D-schedule-lock-pilot-v1",seed=seed,device="cpu",torch_version=torch.__version__,
                    actual_ticks=sum(p["ticks"] for p in panels),rollback=True,native_weight_writes=0,admitted_updates=0,
                    max_realized_margin_error=max(p["max_realized_margin_error"] for p in panels),reach_fit=fit,
                    result=result,panels=panels,elapsed_seconds=time.perf_counter()-opened)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:r=run(Path(t))
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="panels"},allow_nan=False),flush=True)
