"""Fresh physical same/distinct-energy reproduction with locked DEV policies."""
import argparse,gzip,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from ziwago.research.cam_sensory_anchor import SensoryPolicy
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_sensory_pair_probe import (panel,read_pairs,calibrate as cosine_calibrate,
    bits,DEV_NOISE,HELD_NOISE,CONTROL_NOISE,GEOMETRIES,SCENARIOS,build)
DEV=(2221,2237);RESERVE=(2239,2243,2251)
RADII=(0.,.05,.1,.2,.3,.5,.75,1.,1.5,2.)
RATIOS=(.25,.35,.5,.65,.8,.9,1.)
CONFLICT=(-.5,-.25,-.1,0.,.1,.25,.5)
VIEWS=(.5,1.,2.,4.,8.)
NOISE_RATIO=(.25,.5,.75,1.,1.5,2.,4.,8.)
ENERGY_KINDS=("single_second","joint_radius","joint_noise")

def acquire(seeds,noises,policies=None):
    rows=[]
    for seed in seeds:
        for width,load in GEOMETRIES:
            for scenario in SCENARIOS:
                h,x,writes,bank=build(seed,width,load,scenario)
                bank=[dict(r,writer_bits=bits(r["writer_bits"]),writer_width=len(r["writer_bits"])) for r in bank]
                panels=[]
                for noise in noises:
                    conditions=("independent",)
                    if policies is not None:
                        if noise in CONTROL_NOISE:conditions+=("repeat","correlated")
                        if noise==1.:conditions+=("gain_shift",)
                    for condition in conditions:
                        gains=None
                        qs=panel(x,writes,seed,width,scenario,noise,"independent" if condition=="gain_shift" else condition)
                        if condition=="gain_shift":
                            rng=np.random.default_rng(seed+width*1000+1200000);gains=[];shifted=[]
                            for a,b,*tail in qs:
                                s,t=rng.uniform(.6,1.4,size=2).astype(np.float32)
                                shifted.append(((a*s).astype(np.float32),(b*t).astype(np.float32),*tail));gains.append([float(s),float(t)])
                            qs=shifted
                        arms={};common=None
                        available={"observe":SensoryPolicy("pair_energy_observe",.75,.2)} if policies is None else policies
                        for name,p in available.items():
                            witness,a=read_pairs(h,qs,p);arms[name]=a
                            if common is None:common=witness
                            else:assert witness==common
                        panels.append(dict(noise=noise,condition=condition,gains=gains,labels=[q[2] for q in qs],
                            source_indices=[[q[3],q[4],q[5]] for q in qs],witnesses=common,arms=arms))
                rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
                print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def metrics(p,k):
    e=p["energy"];r=e["second"] if k=="single_second" else e["joint"];valid=r["valid"]
    return (r["eid"],r["radius"] if valid else 100.,r["ratio"] if valid else 2.,valid,
            r.get("conflict",0.) if valid else -100.,r.get("view_cap",0.) if valid else 100.,
            r.get("noise_valid",False),r.get("noise_ratio") if r.get("noise_valid") else 100.)

def energy_calibrate(rows):
    obs=[(label,w["pair"]) for f in rows for p in f["panels"] for label,w in zip(p["labels"],p["witnesses"],strict=True)]
    y=np.array([-2 if x=="conflict" else -1 if x is None else x for x,_ in obs]);groups={}
    for k in ENERGY_KINDS:
        a=np.array([metrics(p,k) for _,p in obs]);ids=a[:,0].astype(int)
        good=(y>=0)&(ids==y);bad=(y>=0)&(ids!=y);unknown=y==-1;conflict=y==-2
        nknown=int((y>=0).sum());nu=int(unknown.sum());nc=int(conflict.sum());trials=[]
        for radius in RADII:
            for ratio in RATIOS:
                base=(a[:,1]<=radius)&(a[:,2]<=ratio)&(a[:,3]>0)
                for cf in CONFLICT if k!="single_second" else (0.,):
                    for vc in VIEWS if k!="single_second" else (2.,):
                        br=base if k=="single_second" else base&(a[:,4]>=cf)&(a[:,5]<=vc)
                        for nr in NOISE_RATIO if k=="joint_noise" else (2.,):
                            take=br if k!="joint_noise" else br&(a[:,6]>0)&(a[:,7]<=nr)
                            c,w,u,conf=int((take&good).sum()),int((take&bad).sum()),int((take&unknown).sum()),int((take&conflict).sum())
                            trials.append(dict(kind=k,energy_radius=radius,energy_ratio=ratio,energy_conflict=cf,energy_view_cap=vc,energy_noise_limit=nr,
                                 correct=c,wrong=w,unknown=u,conflict=conf,known_abstention=nknown-c-w,unknown_abstention=nu-u,conflict_abstention=nc-conf))
        safe=[r for r in trials if r["wrong"]==r["unknown"]==0 and (k=="single_second" or r["conflict"]==0)]
        best=max(safe,key=lambda r:(r["correct"],-r["energy_radius"],-r["energy_ratio"],r["energy_conflict"],-r["energy_view_cap"],-r["energy_noise_limit"]))
        groups[k]=dict(best=best,trials=trials)
    return groups

def summary(rows):
    result={};recovery={}
    for f in rows:
        for p in f["panels"]:
            for name,a in p["arms"].items():
                k=(name,f["scenario"],p["noise"],p["condition"])
                s=result.setdefault(k,dict(known=0,unknown=0,conflict=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,conflict_admitted=0))
                for label,r in zip(p["labels"],a["rows"],strict=True):
                    eid=r[1]["chosen_eid"]
                    if label=="conflict":s["conflict"]+=1;s["conflict_admitted"]+=int(eid is not None)
                    elif label is None:s["unknown"]+=1;s["unknown_admitted"]+=int(eid is not None)
                    else:s["known"]+=1;s["correct" if eid==label else "known_abstention" if eid is None else "wrong"]+=1
            if p["condition"]=="independent":
                for i,(label,w) in enumerate(zip(p["labels"],p["witnesses"],strict=True)):
                    if label is None or label=="conflict":continue
                    pair=w["pair"];first=pair["first"]["ranks"][0][0]
                    if first==label:continue
                    e=pair["energy"];r=recovery.setdefault((f["scenario"],p["noise"]),dict(first_cosine_wrong_top=0,second_cosine_true_top=0,
                      pooled_cosine_true_top=0,midpoint_euclidean_true_top=0,second_only_correct=0,consensus_correct=0,single_second_correct=0,joint_radius_correct=0,joint_noise_correct=0))
                    r["first_cosine_wrong_top"]+=1;r["second_cosine_true_top"]+=int(pair["second"]["ranks"][0][0]==label)
                    r["pooled_cosine_true_top"]+=int(pair["pooled_ranks"][0][0]==label);r["midpoint_euclidean_true_top"]+=int(e["joint"]["eid"]==label)
                    for mode in p["arms"]:r[mode+"_correct"]+=int(p["arms"][mode]["rows"][i][1]["chosen_eid"]==label)
    return ([dict(mode=k[0],scenario=k[1],noise=k[2],condition=k[3],**v) for k,v in sorted(result.items())],
            [dict(scenario=k[0],noise=k[1],**v) for k,v in sorted(recovery.items())])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256()
    dev=acquire(DEV,DEV_NOISE);cos={k:v for k,v in cosine_calibrate(dev).items() if k in ("second_only","consensus")};eng=energy_calibrate(dev)
    print("LOCKED",[(k,v["best"]) for group in (cos,eng) for k,v in group.items()],flush=True)
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,calibration=cos,energy_calibration=eng),f,separators=(",",":"),allow_nan=False)
    policies={}
    for k,v in cos.items():
        b=v["best"];policies[k]=SensoryPolicy("pair_energy_admit",b["threshold"],b["margin"],geometry_kind="bisector",geometry_threshold=b["geometry_threshold"],
              radial_kind="query_second",radial_limit=b["radial_limit"],pair_kind=k,pair_agreement=b["pair_agreement"],pair_view_floor=b["pair_view_floor"],energy_kind="cosine")
    for k,v in eng.items():
        b=v["best"];policies[k]=SensoryPolicy("pair_energy_admit",.5,.005,energy_kind=k,**{field:b[field] for field in ("energy_radius","energy_ratio","energy_conflict","energy_view_cap","energy_noise_limit")})
    held=acquire(RESERVE,HELD_NOISE,policies);s,recovery=summary(held)
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_PAIR_ENERGY",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,development=dev,
                calibration=cos,energy_calibration=eng,policies={k:asdict(v) for k,v in policies.items()},held=held,summary=s,recovery=recovery,
                G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD completed",flush=True)
if __name__=="__main__":main()
