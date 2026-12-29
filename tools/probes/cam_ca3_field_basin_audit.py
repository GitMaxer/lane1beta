"""Causal pre-write near-cue basin diagnostic from restored native owner clones.

These diagnostic read ticks are explicitly additional and never affect dosing.
Target is the archived actual writer code, used only for scoring.
"""
import argparse,copy,gzip,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_dose import dose_writer_trial
from tools.probes.cam_observation_curriculum_probe import frozen_sha

MODES=("adaptive","field_deficit","field_protected")
NOISE=(.1,.2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    source=runtime_source_sha256();assert source==raw["source_sha256"]
    diagnostics=[];replay_ticks=0
    for f in raw["held"]:
        if f["scenario"]!="iid":continue
        cfg=HippocampusCfg(n_ec=f["width"],n_dg=128,n_ca3=128,ca3_steps=6)
        start,stop=f["start"],f["stop"];inputs=[torch.tensor(x["input"],dtype=torch.float32) for x in f["samples"]]
        schedule=tuple(data_sha256(x) for x in inputs)
        rng=np.random.default_rng(np.random.SeedSequence([f["seed"],f["width"],14401]))
        near={}
        for t in range(start,stop):
            for noise in NOISE:
                v=rng.normal(size=f["width"])
                x=inputs[t].double().numpy()+noise*np.sqrt(f["width"])*v/np.linalg.norm(v)
                near[t,noise]=torch.tensor(x,dtype=torch.float32)
        for mode in MODES:
            h=Hippocampus(cfg,seed=f["seed"])
            archived=f["arms"][mode]
            with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                                   anchor_sha256=auto_owner_sha(h),disposable=True) as rs:
                with dose_writer_trial(h,mode=mode,start=start,stop=stop,disposable=True) as ds:
                    for t,x in enumerate(inputs):
                        if start<=t<stop:
                            target=np.asarray(archived["receipts"][t]["writer_code"])>0
                            # Each actual preceding writer code only once.
                            rivals={tuple(np.asarray(r["writer_code"])>0) for r in archived["receipts"][:t]}
                            rivals.discard(tuple(target))
                            bank=np.asarray(sorted(rivals),dtype=bool)
                            pre=frozen_sha(h)
                            d=archived["dose_receipts"][t]
                            for noise in NOISE:
                                clone=copy.deepcopy(h)
                                out=clone.step(near[t,noise],ach=.8,adenosine=0.,learn=False)
                                bits=(out.ca3>.5).flatten().numpy()
                                rawbits=(clone._binarize(torch.relu(clone.dg_to_ca3_sparse(out.dg))*.9)>0).numpy()
                                correct=int(np.count_nonzero(bits==target))
                                alt=int(np.count_nonzero(bank==bits,axis=1).max())
                                diagnostics.append(dict(seed=f["seed"],width=f["width"],mode=mode,tick=t+1,noise=noise,
                                    input_sha256=data_sha256(near[t,noise]),dose=d["dose"],novelty=d["novelty"],
                                    field_proposal=d.get("field_proposal"),correct_bits=correct,raw_correct_bits=int(np.count_nonzero(rawbits==target)),
                                    best_rival_bits=alt,actual_ca3_sha256=data_sha256(out.ca3),unique_correct=correct>alt,
                                    rival=correct<alt,tie=correct==alt))
                                assert clone.tick_n==h.tick_n+1 and frozen_sha(h)==pre==frozen_sha(clone)
                        h.reset_ca3_sequence();h.step(x,ach=.8,adenosine=0.,learn=True);replay_ticks+=1
                        assert rs[-1]=={k:v for k,v in archived["receipts"][t].items() if k not in ("family","concept")}
                        assert ds[-1]==archived["dose_receipts"][t]
    totals=defaultdict(Counter)
    for r in diagnostics:
        group="low_dose" if r["dose"]<=.1 else "above_.1"
        for key in ((r["mode"],group),(r["mode"],"all")):
            v=totals[key];v["reads"]+=1;v["unique_correct"]+=r["unique_correct"];v["rival"]+=r["rival"];v["tie"]+=r["tie"];v["correct_bits"]+=r["correct_bits"];v["raw_correct_bits"]+=r["raw_correct_bits"]
    result=dict(source_sha256=source,raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
                training_replay_ticks=replay_ticks,additional_query_ticks=len(diagnostics),
                diagnostics=diagnostics,summary=[dict(mode=k[0],dose_group=k[1],**v) for k,v in totals.items()])
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print(result["summary"],flush=True)

if __name__=="__main__":main()
