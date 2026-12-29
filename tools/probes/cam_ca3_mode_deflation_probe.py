"""Fixed learned native owner comparison with temporary common-mode operators."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_mode_deflation import MODES,projected_operator
from ziwago.research.cam_ec_residual_shrink import fit_shrink
from tools.probes.cam_observation_curriculum_probe import OLD,NOVEL,DISTRACTORS,NOISE,GEOMETRIES,SCENARIOS,counts,dump,frozen_sha
from tools.probes.cam_ec_residual_shrink_probe import write
from tools.probes.cam_dg_margin_probe import score

SEEDS=(2633,2639,2647,2657,2659)


def fixture(seed,width,n,scenario,source):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,148,int(scenario=="cluster")]))
    count=OLD+n+DISTRACTORS+NOVEL
    if scenario=="iid":centers=rng.normal(size=(count,width)).astype(np.float32)
    else:
        base=rng.normal(size=(4,width));centers=(base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    directions=rng.normal(size=(4,n,width)).astype(np.float32)
    rounds=tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=seed)
    common=[(i,centers[i]) for i in range(OLD+n)]
    exposure=[]
    for r,order in enumerate(rounds):
        for i in order:
            c=centers[OLD+i];d=directions[r,i].astype(np.float64)
            x=(c.astype(np.float64)+(.1 if r<2 else .2)*np.sqrt(width)*d/np.linalg.norm(d)).astype(np.float32)
            exposure.append((OLD+i,x))
    distractors=[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)]
    start=len(common)
    prefix=copy.deepcopy(initial);anchors=write(prefix,common,source);pin=frozen_sha(prefix)
    acquisition=copy.deepcopy(prefix);manifest=write(acquisition,exposure,source)
    assert all(r["input_sha256"]==data_sha256(torch.from_numpy(x)) for r,(_,x) in zip(manifest,exposure,strict=True))
    X=torch.from_numpy(centers[:start]);Z=torch.from_numpy(np.stack([x for _,x in exposure]));owners=tuple(i for i,_ in exposure)
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14801,int(scenario=="cluster")]))
    panel=[];ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    for noise in NOISE:
        for rep in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width);q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,rep,q))
    # Do not duplicate EC vectors in read receipts (unchanged across read
    # operators). Retain physical EC hash, DG and CA3 source witnesses.
    refs=[{k:v for k,v in a.items() if k!="ec"} for a in anchors]
    encoders={}
    for encoder in ("native","full"):
        h=copy.deepcopy(prefix);assert frozen_sha(h)==pin
        candidate,fit=fit_shrink(h.w_in_ec,X,Z,owners,mode=encoder,seed=seed+148)
        h.w_in_ec.copy_(candidate)
        checks=[]
        for r,v in zip(anchors,X,strict=True):
            ec=h.encode_ec(v[None,:],ach=.8);orig=torch.tensor(r["ec"],dtype=torch.float32)
            drift=float((ec.flatten()-orig).abs().max())
            dg=h.dg_code(ec*r["scale"],track_usage=False)
            checks.append(dict(ec_drift=drift,dg_unchanged=dg.flatten().nonzero().flatten().tolist()==r["dg"]))
        accepted=max(r["ec_drift"] for r in checks)<=1e-4 and all(r["dg_unchanged"] for r in checks)
        if not accepted:h.w_in_ec.copy_(initial.w_in_ec)
        fit.update(accepted=accepted,prefix_checks=checks,actual_W_sha256=data_sha256(h.w_in_ec))
        ex=write(h,exposure,source);dist=write(h,distractors,source)
        trained=frozen_sha(h);W=h.w_ca3.detach().clone()
        codes=torch.tensor([r["writer_code"] for r in anchors+ex+dist],dtype=torch.float32)
        assert all(data_sha256(codes[i])==r["code_sha256"] for i,r in enumerate(anchors+ex+dist))
        arms={}
        for mode in MODES:
            operator,receipt=projected_operator(W,codes,mode=mode,seed=seed+148)
            read_owner=copy.deepcopy(h);read_owner.w_ca3.copy_(operator)
            result=score(read_owner,panel,refs)
            assert frozen_sha(h)==trained and torch.equal(h.w_ca3,W)
            arms[mode]=dict(read=result,operator=receipt,operator_sha256=data_sha256(operator))
            print(seed,width,scenario,encoder,mode,flush=True)
        encoders[encoder]=dict(fit=fit,exposures=ex,distractors=dist,trained_sha256=trained,
                               learned_W=W.tolist(),learned_W_sha256=data_sha256(W),arms=arms)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=initial.capacity,start=start,
                centers=centers.tolist(),initial_W=initial.w_in_ec.tolist(),grid_freq=initial.grid_freq.tolist(),grid_phase=initial.grid_phase.tolist(),
                anchors=anchors,acquisition=manifest,exposure_inputs=[dict(family=i,input=x.tolist()) for i,x in exposure],
                distractor_inputs=[dict(family=i,input=x.tolist()) for i,x in distractors],
                panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],encoders=encoders)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"];ps["dg"]={"best":{"threshold":2,"margin":1}}
    print("LOCKED prior thresholds",{k:v["best"] for k,v in ps.items()},flush=True)
    held=[fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for encoder in ("native","full"):
        for mode in MODES:
            for channel in ("dg","raw","ca3","concept"):
                rs=[]
                for f in held:
                    r=f["encoders"][encoder]["arms"][mode]["read"]["rows"]
                    for q,v in zip(f["panel"],r,strict=True):
                        rank=v["concept_rank" if channel=="concept" else channel]
                        rs.append((q["label"],q["noise"],rank[0],rank[1],rank[2]))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(encoder=encoder,mode=mode,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_CA3_READ_MODE_DEFLATION_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)
if __name__=="__main__":main()
