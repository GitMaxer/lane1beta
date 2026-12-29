"""Fresh structured unknown lures in attenuated EC complement.

Actual native read-only stress diagnostic. Labels here are synthetic
different-event lures, not proof of semantic differences. No effect on fit.
"""
import argparse,copy,gzip,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_ec_residual_shrink_audit import fit_audit,normalization
from tools.probes.cam_dg_margin_probe import score

MODES=("native","learned","isotropic","full")
NOISE=(.4,.7,1.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    assert runtime_source_sha256()==raw["source_sha256"]
    totals=defaultdict(Counter);diagnostics=[];training_ticks=0;read_ticks=0
    for f in raw["held"]:
        cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
        initial=Hippocampus(cfg,seed=f["seed"]);h=copy.deepcopy(initial)
        X=torch.tensor(f["centers"][:f["start"]],dtype=torch.float32)
        a_norm=normalization(X).numpy()
        _,s,Vh=np.linalg.svd(a_norm,full_matrices=True);rank=int(np.count_nonzero(s>max(1e-10,s[0]*1e-9)));B=Vh[rank:].T
        rng=np.random.default_rng(np.random.SeedSequence([f["seed"],f["width"],14702,int(f["scenario"]=="cluster")]))
        panel=[];ident=[]
        seen={data_sha256(torch.tensor(v,dtype=torch.float32)) for v in f["centers"][:f["start"]]}
        seen.update(data_sha256(torch.tensor(q["input"],dtype=torch.float32)) for q in f["exposure_inputs"]+f["distractor_inputs"])
        for noise in NOISE:
            for i,center in enumerate(X.numpy()):
                x=center.astype(np.float64);R=np.linalg.norm(x);u=x/R
                v=B@rng.normal(size=B.shape[1]);v/=np.linalg.norm(v)
                distance=noise*math.sqrt(len(x))
                c=1-distance**2/(2*R**2);assert -1<c<1
                y=(R*(c*u+math.sqrt(1-c*c)*v)).astype(np.float32)
                assert abs(float(np.linalg.norm(y.astype(np.float64)-x)/math.sqrt(len(x)))-noise)<2e-7
                pin=data_sha256(torch.from_numpy(y));assert pin not in seen;seen.add(pin)
                panel.append((-1,noise,0,y))
                ident.append(dict(anchor=i,noise=noise,input=y.tolist(),input_sha256=pin))
        for x,r in zip(X,f["anchors"],strict=True):
            h.reset_ca3_sequence();o=h.step(x,ach=.8,adenosine=0.,learn=True)
            assert data_sha256(h.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];training_ticks+=1
        for mode in MODES:
            candidate=copy.deepcopy(h);W,_=fit_audit(f,mode,initial);candidate.w_in_ec.copy_(W)
            for inputs,rs in ((f["exposure_inputs"],f["arms"][mode]["exposures"]),(f["distractor_inputs"],f["arms"][mode]["distractors"])):
                for sample,r in zip(inputs,rs,strict=True):
                    candidate.reset_ca3_sequence();o=candidate.step(torch.tensor(sample["input"],dtype=torch.float32),ach=.8,adenosine=0.,learn=True)
                    assert data_sha256(candidate.w_ca3)==r["after_auto_sha256"] and data_sha256(o.dg)==r["dg_sha256"];training_ticks+=1
            qresult=score(candidate,panel,f["anchors"]);read_ticks+=len(panel)
            for q,r in zip(ident,qresult["rows"],strict=True):
                assert q["input_sha256"]==r["input_sha256"]
                for channel in ("ec","dg","raw","ca3"):
                    top,value,gap=r[channel]
                    p=raw["policies"].get(channel,raw["policies"]["ca3"])["best"]
                    accepted=top>=0 and value>=p["threshold"] and gap>=p["margin"] and gap>0
                    s=totals[(mode,channel,q["noise"])];s["n"]+=1;s["admitted"]+=accepted
                    s["anchor_admitted"]+=accepted and top==q["anchor"]
                diagnostics.append(dict(seed=f["seed"],width=f["width"],scenario=f["scenario"],mode=mode,**q,
                    **{k:r[k] for k in ("ec","dg","raw","ca3","actual_ca3_sha256","ec_sha256")}))
      # All lures generated from prefix geometry only after fitting.
    result=dict(source_sha256=raw["source_sha256"],raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                training_replay_ticks=training_ticks,additional_read_ticks=read_ticks,diagnostics=diagnostics,
                summary=[dict(mode=k[0],channel=k[1],noise=k[2],**v) for k,v in totals.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print("lure ticks",training_ticks,read_ticks)
    for r in result["summary"]:print(r)
if __name__=="__main__":main()
