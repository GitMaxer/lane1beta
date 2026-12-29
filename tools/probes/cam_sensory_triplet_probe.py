"""Fresh actual three-view energy / trimmed evidence at matched read cost."""
import argparse,copy,gzip,json,math,itertools
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from ziwago.research.cam_sensory_triplet import sensory_triplet_group
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase33 import anchor_identity
from tools.probes.cam_sensory_pair_probe import bits,compact,build,GEOMETRIES,SCENARIOS
DEV=(2267,2269);RESERVE=(2273,2281,2287)
DEV_NOISE=(0.,.35,.7,1.,1.3);HELD_NOISE=DEV_NOISE+(1.6,)
KINDS=("single_third","pair_first_two","all_three","trimmed")
FIELDS=("energy_radius","energy_ratio","energy_conflict","energy_view_cap","energy_noise_limit","triplet_excess","triplet_alt_radius","triplet_alt_ratio")

def panel(x,writes,seed,width,scenario,noise,condition):
    n=len(x);load=len(writes)
    rng=np.random.default_rng(seed+width*200+100000*SCENARIOS.index(scenario)+int(noise*1000))
    groups=[(i,i,i) for i in range(n)]
    for j in range(load//4):
        a=j;b=(j+4)%load
        if j%3==0:seq=[a,a,b]
        elif j%3==1:seq=[a,a,load+j%(n-load)]
        else:seq=[a,b,(j+8)%load]
        pos=j%3;seq=seq[pos:]+seq[:pos]
        groups.append(tuple(seq))
    eps=rng.normal(size=(len(groups),3,width)).astype(np.float32)
    count=len(groups) if condition=="independent" else n
    order=[int(i) for i in rng.permutation(len(groups)) if i<count]
    result=[]
    for i in order:
        inner=groups[i];q=[]
        for k,a in enumerate(inner):
            if k and condition=="repeat":v=q[0].copy()
            elif k and condition=="correlated":v=x[a]+noise*(.9*eps[i,0]+math.sqrt(1-.9**2)*eps[i,k])
            else:v=x[a]+noise*eps[i,k]
            q.append(v.astype(np.float32))
        a=inner[0];label="conflict" if len(set(inner))>1 else writes[a]["eid"] if a<load else None
        result.append((q,label,inner,i))
    return result

def compact_energy(e):
    return dict(all_three={k:e["all_three"][k] for k in ("joint","singles")},pairs=e["pairs"])

def read_triplets(h,qs,policy):
    c=copy.deepcopy(h);before=anchor_identity(c);tick=c.tick_n;outputs=[]
    with sensory_read_trial(c,policy,disposable=True) as rows:
        for inputs,*_ in qs:
            with sensory_triplet_group(c):
                for q in inputs:outputs.append(c.step(torch.from_numpy(q),ach=.8,adenosine=0.,learn=False))
    assert anchor_identity(c)==before and c.tick_n-tick==3*len(qs)==len(rows)
    witnesses=[];results=[]
    for i,(inputs,*_) in enumerate(qs):
        rs=rows[3*i:3*i+3];out=outputs[3*i:3*i+3]
        for r,o in zip(rs,out,strict=True):
            r["actual_output_sha256"]=data_sha256(o.ca3)
            assert r["dht"] is None and not r["rejected"]
        assert all(r["chosen_eid"] is None and r["triplet"] is None for r in rs[:2])
        t=rs[2]["triplet"];assert t is not None and t["energy"] is not None
        assert t["views"]==[r["triplet_current"] for r in rs]
        assert [r["triplet_witness"] for r in rs]==[q.tolist() for q in inputs]
        witnesses.append(dict(inputs=[r["triplet_witness"] for r in rs],
            views=[dict(input_sha256=v["input_sha256"],tick=v["tick"],cosine_top=v["ranks"][0][0]) for v in t["views"]],
            energy=compact_energy(t["energy"])))
        results.append([compact(r,o) for r,o in zip(rs,out,strict=True)])
    return witnesses,dict(rows=results,physical_ticks=3*len(qs))

def acquire(seeds,noises,policies=None):
    rows=[]
    for seed,widthload,scenario in itertools.product(seeds,GEOMETRIES,SCENARIOS):
        width,load=widthload;h,x,writes,bank=build(seed,width,load,scenario)
        bank=[dict(r,writer_bits=bits(r["writer_bits"]),writer_width=len(r["writer_bits"])) for r in bank]
        panels=[]
        for noise in noises:
            conditions=("independent",) if policies is None or noise not in (.7,1.3) else ("independent","repeat","correlated")
            for condition in conditions:
                qs=panel(x,writes,seed,width,scenario,noise,condition)
                arms={};common=None
                available={"observe":SensoryPolicy("triplet_observe",.75,.2)} if policies is None else policies
                for name,p in available.items():
                    w,a=read_triplets(h,qs,p);arms[name]=a
                    if common is None:common=w
                    else:assert w==common
                panels.append(dict(noise=noise,condition=condition,labels=[q[1] for q in qs],
                    source_indices=[list(q[2])+[q[3]] for q in qs],witnesses=common,arms=arms))
        rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
        print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def grid(kind):
    if kind=="single_third":
        return itertools.product((0.,.1,.25,.5,1.,1.5,2.,3.),(.35,.5,.65,.8,1.),(0.,),(2.,),(2.,),(.1,),(.5,),(.65,))
    if kind=="trimmed":
        return itertools.product((0.,.5,1.,2.),(.5,.8,1.),(0.,.25,.5),(0.,2.,4.,8.),(1.,1.5,2.),(0.,.05,.2),(.5,1.),(.5,.65))
    return itertools.product((0.,.1,.25,.5,1.,1.5,2.,3.),(.35,.5,.65,.8,1.),(-.25,0.,.25,.5),(1.,2.,4.,8.),(.5,1.,1.5,2.,3.),(.1,),(.5,),(.65,))

def feature(r):
    return [r["eid"],r["radius"] if r["valid"] else 100.,r["ratio"] if r["valid"] else 2.,r["valid"],
            r.get("conflict",0.) if r["valid"] else -100.,r.get("view_cap",0.) if r["valid"] else 100.,
            r.get("noise_valid",False),r.get("noise_ratio") if r.get("noise_valid") else 100.]

def joint_mask(a,params):
    r,t,c,v,n,*_=params
    return (a[:,3]>0)&(a[:,1]<=r)&(a[:,2]<=t)&(a[:,4]>=c)&(a[:,5]<=v)&(a[:,6]>0)&(a[:,7]<=n)

def calibration(rows):
    obs=[(label,si,w["energy"]) for f in rows for p in f["panels"] for label,si,w in zip(p["labels"],p["source_indices"],p["witnesses"],strict=True)]
    y=np.array([-2 if v=="conflict" else -1 if v is None else v for v,_,_ in obs])
    conflict=y==-2;known=y>=0;unknown=y==-1
    pair_conflict=np.array([si[0]!=si[1] for _,si,_ in obs])&conflict
    groups={}
    for k in KINDS:
        if k=="trimmed":
            a=[np.array([feature(e["pairs"][j]["energy"]["joint"]) for _,_,e in obs]) for j in range(3)]
            th=[np.array([[p["valid"],p["third_candidate_radius"] if p["valid"] else 100.,p["third_excess"] if p["valid"] else 100.,
                            p["third"]["eid"],p["third"]["radius"] if p["third"]["valid"] else 100.,p["third"]["ratio"] if p["third"]["valid"] else 2.]
                            for _,_,e in obs for p in [e["pairs"][j]]]) for j in range(3)]
        else:a=np.array([feature(e["all_three"]["singles"][2] if k=="single_third" else e["pairs"][0]["energy"]["joint"] if k=="pair_first_two" else e["all_three"]["joint"]) for _,_,e in obs])
        trials=[]
        for params in grid(k):
            if k=="trimmed":
                ids=np.full(len(y),-1,dtype=int);amb=np.zeros(len(y),dtype=bool)
                for z,h in zip(a,th,strict=True):
                    cand=z[:,0].astype(int);r,t,c,v,n,ex,ar,at=params
                    take=joint_mask(z,params)&(h[:,0]>0)&(h[:,1]<=v)&(h[:,2]<=ex)&~((h[:,3]!=cand)&(h[:,4]<=ar)&(h[:,5]<=at))
                    amb|=take&(ids>=0)&(ids!=cand)
                    ids=np.where(take,cand,ids)
                ids[amb]=-1
            else:
                r,t,*_=params;take=(a[:,3]>0)&(a[:,1]<=r)&(a[:,2]<=t) if k=="single_third" else joint_mask(a,params)
                ids=np.where(take,a[:,0].astype(int),-1)
            admitted=ids>=0;co=int((known&(ids==y)).sum());wrong=int((known&admitted&(ids!=y)).sum())
            u=int((unknown&admitted).sum());cf=int((conflict&admitted).sum());pc=int((pair_conflict&admitted).sum())
            trials.append(dict(kind=k,**dict(zip(FIELDS,params,strict=True)),correct=co,wrong=wrong,unknown=u,conflict=cf,pair_conflict=pc))
        safe=[r for r in trials if r["wrong"]==r["unknown"]==0 and (k=="single_third" or (r["pair_conflict"]==0 if k=="pair_first_two" else r["conflict"]==0))]
        if not safe:raise RuntimeError("No safe DEV candidate: "+k)
        best=max(safe,key=lambda r:(r["correct"],-r["energy_radius"],-r["energy_ratio"],r["energy_conflict"],-r["energy_view_cap"],-r["energy_noise_limit"],-r["triplet_excess"],r["triplet_alt_radius"],r["triplet_alt_ratio"]))
        groups[k]=dict(best=best,trials=trials,feasible=len(safe))
    return groups

def summary(rows):
    totals={};recovery={}
    for f in rows:
        for p in f["panels"]:
            for name,a in p["arms"].items():
                k=(name,f["scenario"],p["noise"],p["condition"])
                s=totals.setdefault(k,dict(known=0,unknown=0,conflict=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,conflict_admitted=0))
                for label,r in zip(p["labels"],a["rows"],strict=True):
                    eid=r[-1]["chosen_eid"]
                    if label=="conflict":s["conflict"]+=1;s["conflict_admitted"]+=int(eid is not None)
                    elif label is None:s["unknown"]+=1;s["unknown_admitted"]+=int(eid is not None)
                    else:s["known"]+=1;s["correct" if eid==label else "known_abstention" if eid is None else "wrong"]+=1
            if p["condition"]=="independent":
                for i,(label,w) in enumerate(zip(p["labels"],p["witnesses"],strict=True)):
                    if not isinstance(label,int) or w["views"][0]["cosine_top"]==label:continue
                    r=recovery.setdefault((f["scenario"],p["noise"]),dict(first_wrong=0,pair_true_top=0,centroid_true_top=0,**{k+"_correct":0 for k in KINDS}))
                    r["first_wrong"]+=1;r["pair_true_top"]+=int(w["energy"]["pairs"][0]["energy"]["joint"]["eid"]==label)
                    r["centroid_true_top"]+=int(w["energy"]["all_three"]["joint"]["eid"]==label)
                    for k in KINDS:r[k+"_correct"]+=int(p["arms"][k]["rows"][i][-1]["chosen_eid"]==label)
    return ([dict(mode=k[0],scenario=k[1],noise=k[2],condition=k[3],**v) for k,v in sorted(totals.items())],
            [dict(scenario=k[0],noise=k[1],**v) for k,v in sorted(recovery.items())])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256();dev=acquire(DEV,DEV_NOISE);groups=calibration(dev)
    print("LOCKED",[(k,v["best"],v["feasible"]) for k,v in groups.items()],flush=True)
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,calibration=groups),f,separators=(",",":"),allow_nan=False)
    policies={k:SensoryPolicy("triplet_admit",.5,.005,triplet_kind=k,**{f:v["best"][f] for f in FIELDS}) for k,v in groups.items()}
    held=acquire(RESERVE,HELD_NOISE,policies);s,recovery=summary(held)
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_TRIPLET",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,development=dev,calibration=groups,
                policies={k:asdict(v) for k,v in policies.items()},held=held,summary=s,recovery=recovery,G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD completed",flush=True)
if __name__=="__main__":main()
