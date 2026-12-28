"""Actual native CA3 continuous-cue calibration and untouched test cohorts."""
import argparse,base64,copy,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch
from tools.probes.cam_native_phase71 import inputs
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_native_cue_guard import NativeCueRule,native_cue_trial,physical_features,fit_rule
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

TRAIN=(659,661);DEV=(673,);TEST=(677,683,691);LOADS=(16,32,64,96)
def geometry(row):
    x=torch.tensor(row["cue"],dtype=torch.float32).reshape(1,-1)
    t=torch.frombuffer(bytearray(base64.b64decode(row["trajectory_fp32_base64"],validate=True)),dtype=torch.float32).reshape(row["trajectory_shape"])
    return physical_features(x,t,row["load"])

def observe(seed,load,rule=None):
    x,live=inputs(seed,load,64);h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    schedule=tuple(data_sha256(torch.from_numpy(v)) for v in x);source=runtime_source_sha256()
    with auto_writer_trial(h,policy=AutoPolicy("storkey"),schedule=schedule,source_sha256=source,anchor_sha256=auto_owner_sha(h),disposable=True) as writes:
        for v in x:
            h.reset_ca3_sequence();h.step(torch.from_numpy(v),ach=.8,adenosine=0.,learn=True)
    bank=(torch.tensor([v["writer_code"] for v in writes])>0).int();base=copy.deepcopy(h)
    def run(mode,r):
        owner=copy.deepcopy(base);results=[]
        with native_cue_trial(owner,mode=mode,rule=r,disposable=True) as rows:
            for noise,q in live.items():
                for i,v in enumerate(q):
                    out=owner.step(torch.from_numpy(v),ach=.8,adenosine=0.,learn=False)
                    assert len(rows)==len(results)+1
                    receipt=rows[-1]
                    assert out.ca3.flatten().int().tolist()==receipt["actual_out_bits"]
                    results.append(dict(index=i,noise=noise,known=i<load,input_sha256=data_sha256(torch.from_numpy(v)),receipt=receipt))
        assert owner.tick_n==load+len(results)
        return results
    capture=run("capture",None);guard=None
    if rule is not None:
        guard=run("guard",rule)
        for a,b in zip(capture,guard,strict=True):
            for k in ("index","noise","known","input_sha256"):assert a[k]==b[k]
            for k in ("tick","raw_bits","actual_terminal_bits","cue","source_sha256","trajectory_fp32_base64"):
                assert a["receipt"][k]==b["receipt"][k],(seed,load,k)
    return dict(seed=seed,load=load,source_sha256=source,bank=bank.tolist(),bank_sha256=data_sha256(bank),capture=capture,guard=guard,actual_training_ticks=load)

def score(bits,bank):
    bits=np.asarray(bits,dtype=np.int32);bank=np.asarray(bank,dtype=np.int32);s=(bits==bank).mean(-1)
    i=int(s.argmax());return i,float(s[i])

def totals(fixtures,rule=None,use_actual=False,use_terminal=False):
    ans=dict(bits=0,bit_correct=0,known=0,top1=0,unknown=0,unknown_high=0,selected=0)
    for f in fixtures:
        rows=f["guard"] if use_actual else f["capture"]
        for r in rows:
            g=r["receipt"];raw,X,can=geometry(g)
            if use_terminal:
                assert rule is None and not use_actual
                bits=np.asarray(g["actual_terminal_bits"],dtype=np.int32);selected=np.zeros_like(can)
            elif rule is None:bits=raw.flatten().int().numpy();selected=np.zeros_like(can)
            else:
                selected=can&(rule.score(X)>rule.threshold) if rule.enabled else np.zeros_like(can)
                bits=np.logical_xor(raw.flatten().numpy()>0,selected.flatten()).astype(np.int32)
            if use_actual:assert bits.tolist()==g["actual_out_bits"] and np.flatnonzero(selected[0]).tolist()==g["selected"]
            i,sim=score(bits,f["bank"]);ans["selected"]+=int(selected.sum())
            if r["known"]:
                ans["known"]+=1;ans["top1"]+=i==r["index"];ans["bits"]+=len(bits);ans["bit_correct"]+=int((bits==f["bank"][r["index"]]).sum())
            else:ans["unknown"]+=1;ans["unknown_high"]+=sim>=.9
    return ans

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Fresh output required")
    train=[observe(s,l) for s in TRAIN for l in LOADS];dev=[observe(s,l) for s in DEV for l in LOADS]
    Xs=[];ys=[]
    for f in train:
        for r in f["capture"]:
            if not r["known"]:continue
            raw,X,can=geometry(r["receipt"]);y=(raw.numpy()>0)!=np.asarray(f["bank"][r["index"]])[None,:]
            Xs.append(X[can]);ys.append(y[can])
    X=np.concatenate(Xs);y=np.concatenate(ys)
    raw=totals(dev);candidates=[];best=None
    for ridge in (.001,.01,.1):
        template=fit_rule(X,y,ridge)
        for threshold in (.5,.6,.7,.8,.9,1.,1.2,1.5,2.):
            rule=replace(template,threshold=threshold);s=totals(dev,rule);candidates.append(dict(ridge=ridge,threshold=threshold,metrics=s))
            if s["top1"]>=raw["top1"] and s["unknown_high"]<=raw["unknown_high"] and s["bit_correct"]>raw["bit_correct"]:
                key=(s["bit_correct"],s["top1"],-s["selected"],-ridge,-threshold)
                if best is None or key>best[0]:best=(key,rule,ridge)
    if best is None:rule=replace(fit_rule(X,y,.001),enabled=False);ridge=.001
    else:_,rule,ridge=best
    # No heldout source or label used in the above fit or threshold choice.
    print("locked",ridge,rule.threshold,rule.enabled,raw,totals(dev,rule),flush=True)
    test=[observe(s,l,rule) for s in TEST for l in LOADS];result=totals(test,rule,use_actual=True)
    print("heldout",totals(test),result,flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CONTINUOUS_CUE_GUARD",rule=asdict(rule),ridge=ridge,train_candidates=len(X),
            train=train,dev=dev,dev_candidates=candidates,dev_raw=raw,dev_terminal=totals(dev,use_terminal=True),test=test,test_raw=totals(test),test_terminal=totals(test,use_terminal=True),test_guarded=result,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
