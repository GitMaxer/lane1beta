"""Fresh actual two-view sensory recognition; repeated, correlated, conflict controls."""
import argparse,copy,gzip,json,math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from ziwago.research.cam_sensory_pair import sensory_pair_group
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase33 import anchor_identity
from tools.probes.cam_sensory_radial_probe import build,SCENARIOS,GEOMETRIES

DEV=(2153,2159);RESERVE=(2161,2179,2183)
DEV_NOISE=(0.,.35,.7,1.,1.3);HELD_NOISE=DEV_NOISE+(1.6,)
CONTROL_NOISE=(.7,1.3)
SCORES=(.5,.6,.7,.8,.9,1.)
GAPS=(.005,.025,.05,.1,.2)
GEOM=(0.,.05,.1,.2)
RATIOS=(.35,.5,.65,.8,1.)
AGREEMENT=(-1.,0.,.2,.4,.6,.8)
VIEW_FLOORS=(0.,.4,.6,.75)
KINDS=("first_only","second_only","mean","consensus")

def panel(x,writes,seed,width,scenario,noise,condition):
    n=len(x);load=len(writes)
    # First observation is identical across control arms for the same
    # index; all randomness and grouping are fixed before actual reads.
    rng=np.random.default_rng(seed+width*200+100000*SCENARIOS.index(scenario)+int(noise*1000))
    pairs=[(i,i) for i in range(n)]
    for j in range(load//4):
        # Half known-known within cluster, half unknown-known.
        a=j if j%2==0 else load+j%(n-load)
        b=(j+4)%load
        if a==b:b=(b+4)%load
        pairs.append((a,b))
    eps1=rng.normal(size=(len(pairs),width)).astype(np.float32)
    eps2=rng.normal(size=(len(pairs),width)).astype(np.float32)
    if condition=="independent":count=len(pairs)
    else:count=n
    order=rng.permutation(len(pairs));order=[int(i) for i in order if i<count]
    result=[]
    for i in order:
        a,b=pairs[i];q1=x[a]+noise*eps1[i]
        if condition=="repeat":q2=q1.copy()
        elif condition=="correlated":q2=x[b]+noise*(.9*eps1[i]+math.sqrt(1.-.9**2)*eps2[i])
        else:q2=x[b]+noise*eps2[i]
        label="conflict" if a!=b else writes[a]["eid"] if a<load else None
        result.append((q1.astype(np.float32),q2.astype(np.float32),label,a,b,i))
    return result

def bits(x):
    return np.packbits(np.asarray(x,dtype=np.uint8),bitorder="big").tobytes().hex()

def compact(r,o):
    assert r["actual_output_sha256"]==r["output_sha256"] and r["target_blind"]
    return dict(tick=r["tick"],source=r["source"],chosen_eid=r["chosen_eid"],input_sha256=r["input_sha256"],
        output_sha256=r["output_sha256"],actual_output_sha256=r["actual_output_sha256"],target_blind=r["target_blind"],
        returned_bits=bits(r["returned_bits"]),raw_bits=bits(r["raw_bits"]),native_bits=bits(r["native_bits"]),
        width=len(r["returned_bits"]),mismatch=float(o.mismatch))

def read_pairs(h,qs,policy):
    c=copy.deepcopy(h);before=anchor_identity(c);tick=c.tick_n
    out=[]
    with sensory_read_trial(c,policy,disposable=True) as rows:
        for q1,q2,*_ in qs:
            with sensory_pair_group(c):
                out.append(c.step(torch.from_numpy(q1),ach=.8,adenosine=0.,learn=False))
                out.append(c.step(torch.from_numpy(q2),ach=.8,adenosine=0.,learn=False))
    assert anchor_identity(c)==before and c.tick_n-tick==2*len(qs)==len(rows)
    witnesses=[];results=[]
    for i,(q1,q2,*_) in enumerate(qs):
        a,b=rows[2*i:2*i+2];oa,ob=out[2*i:2*i+2]
        for r,o in ((a,oa),(b,ob)):
            r["actual_output_sha256"]=data_sha256(o.ca3)
            assert r["dht"] is None and not r["rejected"]
        assert a["chosen_eid"] is None and a["pair"] is None and b["pair"] is not None
        assert a["pair_current"]==b["pair"]["first"] and b["pair_current"]==b["pair"]["second"]
        assert a["pair_witness"]==q1.tolist() and b["pair_witness"]==q2.tolist()
        assert a["input_sha256"]==b["pair"]["first_sha256"]
        witnesses.append(dict(first_input=a["pair_witness"],second_input=b["pair_witness"],pair=b["pair"]))
        results.append([compact(a,oa),compact(b,ob)])
    return witnesses,dict(rows=results,physical_ticks=2*len(qs))

def acquire(seeds,noises,policies=None):
    rows=[]
    for seed in seeds:
        for width,load in GEOMETRIES:
            for scenario in SCENARIOS:
                h,x,writes,bank=build(seed,width,load,scenario)
                # Retain exact source receipts, binary bits packed without loss.
                bank=[dict(r,writer_bits=bits(r["writer_bits"]),writer_width=len(r["writer_bits"])) for r in bank]
                panels=[]
                for noise in noises:
                    conditions=("independent",) if policies is None or noise not in CONTROL_NOISE else ("independent","repeat","correlated")
                    for condition in conditions:
                        qs=panel(x,writes,seed,width,scenario,noise,condition)
                        arms={};common=None
                        available={"observe":SensoryPolicy("pair_observe",.75,.2)} if policies is None else policies
                        for name,p in available.items():
                            witness,a=read_pairs(h,qs,p);arms[name]=a
                            if common is None:common=witness
                            else:assert witness==common
                        panels.append(dict(noise=noise,condition=condition,labels=[q[2] for q in qs],
                            source_indices=[[q[3],q[4],q[5]] for q in qs],witnesses=common,arms=arms))
                rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
                print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def metrics(pair,kind):
    if kind in ("first_only","second_only"):
        r=pair["first" if kind=="first_only" else "second"]
        ranked=r["ranks"];g=r["geometry"];rad=r["radial"]
        valid=g["valid"] and pair["second"]["geometry"]["valid"] and rad["valid"]
    else:
        ranked=pair["pooled_ranks"];g=pair["pooled_geometry"];rad=pair["pooled_radial"]
        valid=pair["valid"] and rad["valid"] and (kind!="consensus" or pair["same_top"])
    return (ranked[0][0],ranked[0][1],ranked[0][1]-ranked[1][1],g["bisector"] if valid else -1.,
            rad["query_second"] if valid else 2.,valid,pair["agreement"],pair["min_view_score"])

def calibrate(rows):
    obs=[(label,w["pair"]) for f in rows for p in f["panels"] for label,w in zip(p["labels"],p["witnesses"],strict=True)]
    y=np.array([-2 if x=="conflict" else -1 if x is None else x for x,_ in obs]);groups={}
    for kind in KINDS:
        a=np.array([metrics(p,kind) for _,p in obs]);ids=a[:,0].astype(int)
        good=(y>=0)&(ids==y);bad=(y>=0)&(ids!=y);unknown=y==-1;conflict=y==-2
        nknown=int((y>=0).sum());nu=int(unknown.sum());nc=int(conflict.sum())
        trials=[]
        agree_levels=(-1.,) if kind in ("first_only","second_only") else AGREEMENT
        floor_levels=(0.,) if kind in ("first_only","second_only") else VIEW_FLOORS
        for th in SCORES:
            for gap in GAPS:
                for gt in GEOM:
                    base=(a[:,1]>=th)&(a[:,2]>=gap)&(a[:,3]>=gt)&(a[:,5]>0)
                    for rt in RATIOS:
                        br=base&(a[:,4]<=rt)
                        for ag in agree_levels:
                            for floor in floor_levels:
                                take=br if kind in ("first_only","second_only") else br&(a[:,6]>=ag)&(a[:,7]>=floor)
                                c,w,u,cf=int((take&good).sum()),int((take&bad).sum()),int((take&unknown).sum()),int((take&conflict).sum())
                                trials.append(dict(kind=kind,threshold=th,margin=gap,geometry_threshold=gt,radial_limit=rt,
                                    pair_agreement=ag,pair_view_floor=floor,correct=c,wrong=w,unknown=u,conflict=cf,
                                    known_abstention=nknown-c-w,unknown_abstention=nu-u,conflict_abstention=nc-cf))
        safe=[r for r in trials if r["wrong"]==r["unknown"]==0 and (kind in ("first_only","second_only") or r["conflict"]==0)]
        if not safe:raise RuntimeError("No DEV policy")
        best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"],-r["radial_limit"],r["pair_agreement"],r["pair_view_floor"]))
        groups[kind]=dict(best=best,trials=trials)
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
                    pair=w["pair"];first=pair["first"]["ranks"][0][0];second=pair["second"]["ranks"][0][0]
                    if first==label:continue
                    r=recovery.setdefault((f["scenario"],p["noise"]),dict(first_wrong_top=0,second_true_top=0,same_wrong_top=0,pooled_true_top=0,
                        first_only_wrong_admitted=0,mean_restored_after_first_wrong=0,mean_wrong_after_first_wrong=0,consensus_correct_after_first_wrong=0))
                    r["first_wrong_top"]+=1;r["second_true_top"]+=int(second==label);r["same_wrong_top"]+=int(second==first)
                    r["pooled_true_top"]+=int(pair["pooled_ranks"][0][0]==label)
                    first_c=p["arms"]["first_only"]["rows"][i][1]["chosen_eid"]
                    mean=p["arms"]["mean"]["rows"][i][1]["chosen_eid"];con=p["arms"]["consensus"]["rows"][i][1]["chosen_eid"]
                    r["first_only_wrong_admitted"]+=int(first_c is not None and first_c!=label)
                    r["mean_restored_after_first_wrong"]+=int(mean==label);r["mean_wrong_after_first_wrong"]+=int(mean is not None and mean!=label)
                    r["consensus_correct_after_first_wrong"]+=int(con==label)
    return ([dict(mode=k[0],scenario=k[1],noise=k[2],condition=k[3],**v) for k,v in sorted(result.items())],
            [dict(scenario=k[0],noise=k[1],**v) for k,v in sorted(recovery.items())])

def unavailable_control():
    h,x,writes,bank=build(2213,32,8,"iid");t=h.tick_n
    p=SensoryPolicy("pair_admit",.5,.005,geometry_kind="bisector",geometry_threshold=0.,radial_kind="query_second",radial_limit=.8)
    with sensory_read_trial(h,p,disposable=True) as rows:
        # Two separate singleton groups; cannot synthesize a complete pair.
        for j in (0,1):
            with sensory_pair_group(h):h.step(torch.from_numpy(x[j]),ach=.8,adenosine=0.,learn=False)
    assert h.tick_n-t==2 and all(r["chosen_eid"] is None and r["pair"] is None for r in rows)
    return dict(writes=len(writes),physical_ticks=2,rows=[dict(tick=r["tick"],chosen_eid=r["chosen_eid"],pair=r["pair"],source=r["source"],
                        input_sha256=r["input_sha256"],output_sha256=r["output_sha256"]) for r in rows])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256()
    dev=acquire(DEV,DEV_NOISE);groups=calibrate(dev)
    print("LOCKED",[(k,v["best"]) for k,v in groups.items()],flush=True)
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,calibration=groups),f,separators=(",",":"),allow_nan=False)
    policies={}
    for k in KINDS:
        b=groups[k]["best"];policies[k]=SensoryPolicy("pair_admit",b["threshold"],b["margin"],geometry_kind="bisector",geometry_threshold=b["geometry_threshold"],
                    radial_kind="query_second",radial_limit=b["radial_limit"],pair_kind=k,pair_agreement=b["pair_agreement"],pair_view_floor=b["pair_view_floor"])
    held=acquire(RESERVE,HELD_NOISE,policies);s,recovery=summary(held);missing=unavailable_control()
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_PAIR",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,development=dev,
                calibration=groups,policies={k:asdict(v) for k,v in policies.items()},held=held,summary=s,recovery=recovery,
                unavailable=missing,G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD summary",s,"RECOVERY",recovery,flush=True)
if __name__=="__main__":main()
