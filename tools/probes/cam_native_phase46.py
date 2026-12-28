"""Actual native CA3 source-cue recovery and outgoing link evidence gate."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_gap import GapPolicy,gap_owner_sha,gap_link_trial
from ziwago.research.cam_gap_source_cue import GapSourceCapture,GapCuePolicy,gap_cue_trial,actual_gap_cue_predict
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase45 import plan

def run(seed,width=64):
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6)
    codes,events=plan(seed,width=width)
    schedule=tuple((learn,t,o,data_sha256(torch.from_numpy(x))) for learn,t,o,x in events)
    source=runtime_source_sha256();rng=np.random.default_rng(seed+10000)
    q=[(x+.25*rng.normal(size=width)).astype(np.float32) for x in codes.reshape(-1,width)]
    q.extend(rng.normal(size=(8,width)).astype(np.float32))
    arms={};common=None
    for name in ("fixed","decay","sham"):
        h=Hippocampus(cfg,seed=seed);capture=GapSourceCapture();start=gap_owner_sha(h)
        with gap_link_trial(h,policy=GapPolicy(name,tau=12,max_gap=32),schedule=schedule,source_sha256=source,
                            anchor_sha256=start,disposable=True,capture=capture) as receipts:
            for learn,t,o,x in events:
                if learn:h.reset_ca3_sequence()
                h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=learn)
        writer=[v for v in receipts if v["learn"]]
        identity=dict(w_ca3=data_sha256(h.w_ca3),w_assoc=data_sha256(h.w_ca3_assoc),source_codes=[r["code_sha256"] for r in writer])
        if common is None:common=identity
        elif identity!=common:raise RuntimeError("Actual source writers differ")
        entries=capture._entries;pin=capture.manifest_sha256
        bank=torch.tensor([v["actual_writer_code"] for v in writer],dtype=torch.float32)
        keys=[(r["trajectory"],r["ordinal"]) for r in writer]
        start_read=h.tick_n
        outcomes=[]
        def score(bits):
            if bits is None:return None
            b=torch.tensor(bits,dtype=torch.float32)
            scores=(bank==b).float().mean(-1)
            top=torch.argsort(scores,descending=True,stable=True)
            return dict(top1=int(top[0]),top1_score=float(scores[top[0]]),margin=float(scores[top[0]]-scores[top[1]]))
        with gap_cue_trial(h,capture=capture,policy=GapCuePolicy(),source_sha256=source,manifest_sha256=pin,disposable=True) as rows:
            for i,x in enumerate(q):
                result=actual_gap_cue_predict(h,torch.from_numpy(x))
                target=None;expected=None;eligible=False
                if i<len(writer):
                    k=keys[i];expected=writer[i]["tick"]
                    target=keys.index((k[0],k[1]+1)) if (k[0],k[1]+1) in keys else None
                    eligible=target is not None and writer[target]["tick"]-writer[i]["tick"]<=32
                outcomes.append(dict(index=i,expected_source_tick=expected,target=target,eligible=eligible,
                               native_score=score(result["native_prediction"]),source_score=score(result["predicted_bits"])))
        assert h.tick_n-start_read==len(q) and len(rows)==len(q)
        arms[name]=dict(receipts=receipts,start_sha256=start,source_identity=identity,source_manifest_sha256=pin,
           matrix_sha256=capture._matrix,entries=[{**e,"input":e["input"].tolist(),"code":e["code"].int().tolist()} for e in entries],
           reads=rows,outcomes=outcomes,seq_after_sha256=data_sha256(h.w_ca3_seq),physical_training_ticks=len(events),physical_reads=len(q))
        print(seed,name,sum(x["eligible"] and x["native_score"]["top1"]==x["target"] for x in outcomes),
              sum(x["eligible"] and x["source_score"] is not None and x["source_score"]["top1"]==x["target"] for x in outcomes),
              sum(not x["eligible"] and x["source_score"] is not None for x in outcomes),flush=True)
    return dict(seed=seed,width=width,source_sha256=source,eta_ca3=cfg.eta_ca3,arms=arms)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[109,113,127]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CA3_GAP_SOURCE_CUE_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
