"""Actual native local CA3 soft-information surrogate against strong controls."""
import argparse,copy,json
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_information import information_writer_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def inputs(seed,load,width):
    rng=np.random.default_rng(seed+load)
    x=rng.normal(size=(load,width)).astype(np.float32)
    live={}
    for noise in (0.,.25,.5):
        live[noise]=np.concatenate([(x+noise*rng.normal(size=x.shape)).astype(np.float32),rng.normal(size=(8,width)).astype(np.float32)])
    return x,live

def run(seed,load,width=64,n=128):
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=n,ca3_steps=6)
    initial=Hippocampus(cfg,seed=seed);x,live=inputs(seed,load,width)
    schedule=tuple(data_sha256(torch.from_numpy(v)) for v in x)
    source=runtime_source_sha256();start=auto_owner_sha(initial)
    rng=np.random.default_rng(seed+10000+load)
    flips={rate:rng.random((load,n))<rate for rate in (0.,.1,.25)}
    result={};identity=None
    for name in ("native","storkey","logistic","logistic_zero","information"):
        h=copy.deepcopy(initial)
        with auto_writer_trial(h,policy=AutoPolicy("logistic" if name in ("logistic_zero","information") else name),schedule=schedule,source_sha256=source,anchor_sha256=start,disposable=True) as receipts, \
                (information_writer_trial(h,strength=0. if name=="logistic_zero" else .5,disposable=True) if name in ("logistic_zero","information") else nullcontext([])) as information:
            for v in x:
                h.reset_ca3_sequence();h.step(torch.from_numpy(v),ach=.8,adenosine=0.,learn=True)
        assert h.tick_n==load and h.n_stored==load
        bank=torch.tensor([v["writer_code"] for v in receipts],dtype=torch.float32)
        binary=(bank>0).float()
        other=dict(codes=[v["code_sha256"] for v in receipts],seq=data_sha256(h.w_ca3_seq),assoc=data_sha256(h.w_ca3_assoc))
        if identity is None:identity=other
        elif identity!=other:raise RuntimeError("Actual native source codes or unrelated matrices changed")
        def score(bits):
            bits=bits.flatten();scores=(binary==bits).float().mean(-1);top=torch.argsort(scores,descending=True,stable=True)
            return dict(bits=bits.int().tolist(),top1=int(top[0]),top1_score=float(scores[top[0]]),
                        margin=float(scores[top[0]]-scores[top[1]]))
        direct=[]
        before=h.tick_n
        for rate,mask in flips.items():
            for i,xi in enumerate(bank):
                cue=xi.clone();cue[torch.from_numpy(mask[i])]*=-1
                read=h.ca3_retrieve(cue)
                direct.append(dict(index=i,noise=rate,cue=cue.int().tolist(),**score(read)))
        assert h.tick_n==before
        real=[];learned=data_sha256([h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc])
        for noise,q in live.items():
            for i,v in enumerate(q):
                out=h.step(torch.from_numpy(v),ach=.8,adenosine=0.,learn=False)
                # Reconstruct the present raw projection from the actual
                # native DG output using the same read-only projection.
                raw=torch.relu(h.dg_to_ca3_sparse(out.dg))*.9
                rawbits=(h._binarize(raw)>0).float()
                real.append(dict(index=i,known=i<load,noise=noise,tick=h.tick_n,input_sha256=data_sha256(torch.from_numpy(v)),
                    actual_ca3_sha256=data_sha256(out.ca3),raw=score(rawbits),completed=score(out.ca3)))
        assert data_sha256([h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc])==learned
        result[name]=dict(receipts=receipts,information=information,identity=identity,direct=direct,actual_queries=real,capacity=h.capacity,
            auto_sha256=data_sha256(h.w_ca3),actual_training_ticks=load,actual_read_ticks=h.tick_n-before,
            source_density=float(binary.mean()),auto_rms=float(h.w_ca3.square().mean().sqrt()))
        acc=sum(v["known"] and v["completed"]["top1"]==v["index"] for v in real)
        print(seed,load,name,"direct",sum(v["top1"]==v["index"] for v in direct),"live",acc,flush=True)
    assert result["logistic"]["auto_sha256"]==result["logistic_zero"]["auto_sha256"] and result["logistic"]["direct"]==result["logistic_zero"]["direct"] and result["logistic"]["actual_queries"]==result["logistic_zero"]["actual_queries"]
    return dict(seed=seed,load=load,width=width,n_ca3=n,source_sha256=source,initial_sha256=start,arms=result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[557,563,569]);p.add_argument("--loads",type=int,nargs="+",default=[16,32,64,96]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or not a.loads or any(not 2<=x<=128 for x in a.loads):
        p.error("Unused output and unique bounded seeds/loads")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CA3_SOFT_INFORMATION_WRITER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
