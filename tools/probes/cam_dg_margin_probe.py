"""Actual native EC→DG supervised competitive margin, frozen prefix control."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_dg_margin import MODES,dg_margin_trial
from tools.probes.cam_observation_curriculum_probe import OLD,NOVEL,DISTRACTORS,NOISE,GEOMETRIES,SCENARIOS,counts,records,dump,frozen_sha,bits
from tools.probes.cam_observation_phase_geometry_probe import geodesic_directions

SEEDS=(2539,2543,2549,2551,2557)


def score(h,panel,anchors):
    bank=np.asarray([a["writer_code"] for a in anchors])>0
    cells=[a["concept"] for a in anchors];dg_bank=[set(a["dg"]) for a in anchors]
    ec_bank=None
    if "ec" in anchors[0]:
        ec_bank=torch.tensor([a["ec"] for a in anchors],dtype=torch.float64)
        ec_bank=ec_bank/ec_bank.norm(dim=1,keepdim=True).clamp(min=1e-12)
    clone=copy.deepcopy(h);before=frozen_sha(clone);start=clone.tick_n;rows=[]
    for label,noise,rep,x in panel:
        inp=torch.from_numpy(x)
        out=clone.step(inp,ach=.8,adenosine=0.,learn=False)
        raw=clone._binarize(torch.relu(clone.dg_to_ca3_sparse(out.dg))*.9)>0
        complete=out.ca3>.5
        win=tuple(out.dg.flatten().nonzero().flatten().tolist())
        row=dict(tick=clone.tick_n,raw_bits=bits(raw),ca3_bits=bits(complete),dg_indices=win,
                 actual_ca3_sha256=data_sha256(out.ca3),concept=clone.last_winner_concept_idx,
                 ec_sha256=data_sha256(out.ec),input_sha256=data_sha256(inp))
        for name,v in (("raw",raw),("ca3",complete)):
            overlaps=np.count_nonzero(bank==v.flatten().numpy(),axis=1)
            order=np.argsort(-overlaps,kind="stable")
            row[name]=[int(order[0]) if overlaps[order[0]]>overlaps[order[1]] else -1,int(overlaps[order[0]]),int(overlaps[order[0]]-overlaps[order[1]])]
        overlaps=[len(set(win)&v) for v in dg_bank];order=sorted(range(len(overlaps)),key=lambda i:(-overlaps[i],i))
        a,b=order[:2];row["dg"]=[a if overlaps[a]>overlaps[b] else -1,overlaps[a],overlaps[a]-overlaps[b]]
        ec=out.ec.flatten()
        if ec_bank is not None:
            v=ec.double();similarity=ec_bank@(v/v.norm().clamp(min=1e-12))
            ec_order=sorted(range(len(similarity)),key=lambda i:(-float(similarity[i]),i))
            aa,bb=ec_order[:2]
            row["ec_vector"]=ec.tolist()
            row["ec"]=[aa if similarity[aa]>similarity[bb] else -1,float(similarity[aa]),float(similarity[aa]-similarity[bb])]
        sim=clone.w_concept@(ec/ec.norm().clamp(min=1e-6));best=int(sim.argmax())
        assert best==row["concept"]
        ordered=sim.sort(descending=True).values
        row["concept_rank"]=[cells.index(best) if cells.count(best)==1 else -1,float(ordered[0]),float(ordered[0]-ordered[1])]
        row["concept_scores"]=sim.tolist();rows.append(row)
    assert frozen_sha(clone)==before==frozen_sha(h) and clone.tick_n-start==len(panel)
    return dict(rows=rows,start_tick=start,learned_sha256=before,physical_ticks=len(panel))


def fixture(seed,width,n,scenario,source):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,146,int(scenario=="cluster")]))
    count=OLD+n+DISTRACTORS+NOVEL
    if scenario=="iid":centers=rng.normal(size=(count,width)).astype(np.float32)
    else:
        base=rng.normal(size=(4,width));centers=(base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    dirs=rng.normal(size=(4,n,width)).astype(np.float32)
    rounds=tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=seed)
    A=initial.grid_freq.double().numpy()[:,None]*initial.w_in_ec.double().numpy()
    variants=[geodesic_directions(centers[OLD+i],A,dirs[:,i],low=True,antithetic=False) for i in range(n)]
    common=[(i,centers[i]) for i in range(OLD+n)]
    exposure=[]
    for r,order in enumerate(rounds):
        for i in order:
            c=centers[OLD+i]
            if r==0:x=c
            elif r==1:x=variants[i][1]
            else:
                d=dirs[r,i].astype(np.float64);x=(c.astype(np.float64)+(.1 if r==2 else .2)*np.sqrt(width)*d/np.linalg.norm(d)).astype(np.float32)
            exposure.append((OLD+i,x))
    distractors=[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)]
    samples=common+exposure+distractors
    xs=[torch.from_numpy(x) for _,x in samples];labels=tuple(i for i,_ in samples)
    schedule=tuple(data_sha256(x) for x in xs);start=len(common);stop=start+len(exposure)
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14601,int(scenario=="cluster")]))
    panel=[];ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    for noise in NOISE:
        for rep in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width);q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,rep,q))
    arms={};anchors=None;baseline=None
    for mode in MODES:
        h=copy.deepcopy(initial);native=[]
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                               anchor_sha256=auto_owner_sha(h),disposable=True) as rs:
            with dg_margin_trial(h,families=labels,start=start,stop=stop,mode=mode,seed=seed+146,disposable=True) as (observe,dg):
                for t,(family,x) in enumerate(zip(labels,xs,strict=True),1):
                    h.reset_ca3_sequence();out=h.step(x,ach=.8,adenosine=0.,learn=True)
                    native.append(dict(**rs[-1],family=family,concept=h.last_winner_concept_idx))
                    observe(x,out)
                    if t==start:
                        a=[dict(**r,dg=list(v["dg"])) for r,v in zip(native,dg,strict=True)]
                        if mode=="native":
                            anchors=a;baseline=score(h,panel,anchors)
                        else:assert anchors==a
                    if t==stop:post=score(h,panel,anchors)
        retained=score(h,panel,anchors)
        arms[mode]=dict(post=post,retention=retained,receipts=native,dg_receipts=dg,
                        final_tick=h.tick_n,n_stored=h.n_stored)
        # Exact causal read cut: restore only original EC→DG matrix on
        # retained clone while keeping the learned downstream CA3 matrix.
        if mode in ("free","protected"):
            off=copy.deepcopy(h);off.w_ec_dg.copy_(initial.w_ec_dg)
            arms[mode]["ablation"]=score(off,panel,anchors)
        print(seed,width,scenario,mode,flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=initial.capacity,start=start,stop=stop,
                centers=centers.tolist(),rounds=rounds,train_inputs=[x.tolist() for x in xs],labels=labels,
                initial_W=initial.w_ec_dg.tolist(),thresholds=initial.dg_thresh.tolist(),
                anchors=anchors,baseline=baseline,panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"]
    ps["dg"]={"best":{"threshold":2,"margin":1}}
    print("LOCKED prior thresholds",{k:v["best"] for k,v in ps.items()},flush=True)
    held=[fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention","ablation") if mode in ("free","protected") else ("post","retention"):
            for channel in ("dg","raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_DG_COMPETITIVE_MARGIN_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)
if __name__=="__main__":main()
