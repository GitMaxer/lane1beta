"""One-skill preregistered native feasibility campaign. No admission/write."""
import argparse,json,os,tempfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import agn10c_native as native
from agn10c_temporal import Spec,DOSE,HORIZON,ACTION_TICKS
from lattice import ARMS,TRAIN,CHECK,LEVELS,PROBE_DOSE,Samples,Graph,LatticeEpisode,comparison

VERSION="AGN10E-joint-event-lattice-v1"
SEEDS=(19603,19607)

def atomic_json(path,r):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(r,f,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        d=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def specs(states,atoms,arms):
    return {arm:[Spec(s,None if arm=="base" else a) for s,a in zip(states,atoms,strict=True)] for arm in arms}

class Campaign:
    def __init__(self):
        self.graph=Graph();self.quantum=LEVELS[0];self.operator="pullback";self.arm="base";self.probe=False
        self.samples=Samples();self.last_base=None
    @contextmanager
    def scope(self):
        old_fork,old_episode=native.fork,native.Episode
        def factory(specs):return LatticeEpisode(specs,self.arm,PROBE_DOSE if self.probe else self.quantum,self.graph,self.operator)
        def wrapper(q,src,k,seed,anchor,w,field,arm,specs,collect=False):
            self.arm=arm
            path,cost=old_fork(q,src,k,seed,anchor,w,field,arm,specs,collect or self.probe)
            if self.probe:
                if arm=="base":self.last_base=(anchor,k,path)
                else:
                    if self.last_base is None or self.last_base[:2]!=(anchor,k):raise RuntimeError("unmatched FIT pulse")
                    self.samples.observe(self.phase,int(arm[5:]),self.last_base[2],path,cost,self.atoms)
            return path,cost
        native.Episode=factory;native.fork=wrapper
        try:yield self
        finally:
            native.Episode=old_episode;native.fork=old_fork;self.last_base=None

def score(panel,ref="temporal"):
    matches=comparison(panel,ref)
    gate=native.arm_gate(panel,ref)
    lost=sum(r["role_guard"][ref]["role_lost"] for r in panel["rows"])
    return dict(match=matches,gate=gate,role_lost=lost)

def elect_level(panels):
    # The entire train cohort, exact positive joint groups first. If no
    # positive joint feasibility, run conservative diagnostic only.
    reports=[score(p) for p in panels]
    def rank(i):
        m=reports[i]["match"]
        return (m["matched_groups"],int(m["all_exact"]),sum(x["exact_positive"] for x in m["arms"].values()),-LEVELS[i])
    i=max(range(len(LEVELS)),key=rank)
    return LEVELS[i],reports

def metric_advantage(p):
    # Compare identical actual receipt vectors across operators (not
    # merely identical nominal cap); no gain from excluding failed paths.
    d=comparison(p,"pullback")["arms"]["metric"]
    m=native.arm_gate(p,"metric");g=native.arm_gate(p,"pullback")
    lost=sum(r["role_guard"]["metric"]["role_lost"] for r in p["rows"])
    return bool(d["exact"]==d["pairs"] and d["exact_positive"]>0 and m["calibrated"] and lost==0 and m["gain"]>g["gain"]+1e-12)

def evaluate(panel,operator,fit_ok):
    # Reuse physical native gate for metabolic, context, diversity and
    # actual spike+MESH changes; enforce all strong equal-dose comparisons.
    v=native.evaluate(panel,False)
    match=comparison(panel);v["actual_match"]=match
    v["operator"]=operator;v["fit_ok"]=bool(fit_ok)
    controls=[a for a in ARMS[1:] if a not in ("temporal",operator)]
    v["passed"]=bool(v["passed"] and fit_ok and match["all_exact"] and match["phases"]>=2 and
        v["gates"]["temporal"]["gain"]>max(v["gates"][a]["gain"] for a in controls)+1e-12)
    return v

def run(seed,root,output):
    if seed not in SEEDS:raise ValueError("unregistered qualification seed")
    q=native.scaled_owner(seed,root,columns=4,neurons=64,stochastic=True)
    start=time.perf_counter();campaign=Campaign()
    result=dict(version=VERSION,seed=seed,columns=4,neurons=64,device="cpu",panels=[],complete=False,
                admitted_updates=0,native_weight_writes=0,scope="A-only feasibility",
                dose_cap=DOSE,action_ticks=ACTION_TICKS,horizon=HORIZON,
                torch_version=torch.__version__,numpy_version=np.__version__)
    def save():
        result["actual_ticks"]=sum(p["ticks"] for p in result["panels"])
        result["elapsed_seconds"]=time.perf_counter()-start
        atomic_json(str(output)+".checkpoint",result)
    def panel(stage,groups,phases,sp,atoms=None,collect=False):
        p,pairs,features=native.panel(q,src,seed,w,mw,stage,groups,phases,sp,atoms,collect)
        result["panels"].append(p);save()
        return p,pairs,features
    try:
        if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):raise ValueError("empty physical branch")
        q.to("cpu");src=native.WideSource(q,seed,root);initial=native._checkpoint(q);w=native._native_sha(q);mw=native.mesh_weights(q)
        states=[native.Stable(64) for _ in range(4)]
        before=[s.digest() for s in states]
        with campaign.scope():
            # Full prior native FIT acquisition, unchanged role/context witnesses.
            p,pairs,_=panel("agn10-fit"+native.NAMES[0],native.FIT[0],native.FP,dict(base=[Spec(s) for s in states]),collect=True)
            atoms,anchors,legacy,evidence=native.acquire(pairs,states);del pairs,anchors,legacy
            result["acquisition"]=dict(active_zones=sum(bool(a.receiver.rank) for a in atoms),evidence=evidence)
            save()
            campaign.probe=True;campaign.atoms=atoms
            for ph in TRAIN+CHECK:
                campaign.phase=ph
                panel("agn10e-fit-isolated",[native.FIT[0][0]],[ph],specs(states,atoms,("base",)+tuple("probe"+str(z) for z in range(4))),atoms)
            campaign.probe=False;campaign.last_base=None
            campaign.graph,graph_summary=campaign.samples.fit()
            result["graph"]=graph_summary
            save();print("FIT graph",graph_summary,flush=True)
            sp=specs(states,atoms,ARMS);train=[]
            for level in LEVELS:
                campaign.quantum=level
                p,_,_=panel("agn10e-fit-lattice-train",[native.FIT[0][0]],TRAIN,sp,atoms)
                train.append(p)
            chosen,reports=elect_level(train);campaign.quantum=chosen
            # Hold operator fixed during both FIT comparisons. It may be
            # selected only after the independent validation cohort.
            p,_,_=panel("agn10e-fit-lattice-check",[native.FIT[0][1]],CHECK,sp,atoms)
            validation=score(p)
            selected_train=train[LEVELS.index(chosen)]
            campaign.operator="metric" if metric_advantage(selected_train) and metric_advantage(p) else "pullback"
            if campaign.operator=="metric":validation=score(p,"metric")
            train_gate=score(selected_train,campaign.operator)
            fit_ok=bool(train_gate["match"]["all_exact"] and train_gate["match"]["phases"]>=2 and
                validation["match"]["all_exact"] and validation["match"]["phases"]>=2)
            result["fit"]=dict(levels=list(LEVELS),chosen=chosen,train=reports,selected_train=train_gate,
                validation=validation,operator=campaign.operator,qualified=fit_ok,
                train_phases=list(TRAIN),check_phases=list(CHECK))
            save()
            print("FIT selected",chosen,campaign.operator,"joint feasible",fit_ok,flush=True)
            p,_,_=panel("agn10e-cal-A",[native.CAL[0]],native.CP,sp,atoms)
            result["cal"]=evaluate(p,campaign.operator,fit_ok)
            print("CAL",result["cal"]["passed"],"gain",result["cal"]["gates"]["temporal"]["gain"],"dose",
                result["cal"]["dose"]["arms"]["temporal"]["spent"],flush=True)
            save()
            if result["cal"]["passed"]:
                p,_,_=panel("agn10e-confirm-A",native.CONFIRM[0],native.CONF_PHASE,sp,atoms)
                result["confirm"]=evaluate(p,campaign.operator,fit_ok)
            else:result["confirm"]=None
        if native._checkpoint(q)!=initial or native._native_sha(q)!=w or native.mesh_weights(q)!=mw or before!=[s.digest() for s in states]:
            raise RuntimeError("campaign rollback")
        result.update(rollback=True,complete=True,admission_reason="diagnostic_only_no_serialized_solo_prior_held",
                      max_realized_margin_error=max(p["max_realized_margin_error"] for p in result["panels"]),
                      realized_margin_slots=sum(p["predictor_slots"] for p in result["panels"]))
        save();atomic_json(output,result)
        print("COMPLETE",seed,result["actual_ticks"],flush=True)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True,choices=SEEDS);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:run(a.seed,Path(t),a.output)
