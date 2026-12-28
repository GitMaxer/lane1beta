#!/usr/bin/env python3
"""V68 current main independently acquired actual public-BPE subspace parity."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from functools import wraps
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research.public_bpe_helpers import check_assets,construct,verify_codec
from tools.probes.deep_research.native_continual import SequenceCase,assert_disjoint_sequence_families,capture_training_sequence,compute_projector_proposal,score_closed_loop
from tools.probes.deep_research.subspace_projector import SubspaceProjector
from ziwago.organism.trainer_handoff import data_sha256

def inventory(core,seed):
    out=[]
    for split,templates in (("train",("The small mark is {a}, then the large mark is {b}. Say their colors in order.","The left mark shows {a}; the right mark shows {b}. Name both from left to right.")),
        ("holdout",("A sequence starts with {a}, ends with {b}. Repeat the colors in order.","We see {a} before {b}. Name the two colors in order."))):
        cases=[]
        for j,t in enumerate(templates):
            family=f"{seed}:{split}:{j}";match=[]
            for orient,(a,b) in enumerate((("white","black"),("black","white"))):
                p=t.format(a=a,b=b);target=tuple(core.encode_text(f"{a} {b}"))+(core.eos_token_id,)
                if len(target)!=3:raise RuntimeError("actual BPE target length")
                match.append(SequenceCase(f"{family}:{orient}",family,p,"old_"+split,target))
            if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
            cases.extend(match)
        out.append(tuple(cases))
    assert_disjoint_sequence_families(*out)
    return tuple(out)
def capture_actual(core,case):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name);rows=[];start=core.chemistry.tick
    @wraps(native)
    def obs(*args,**kw):
        first=core.chemistry.tick;out=native(*args,**kw);rows.append((first,core.chemistry.tick));return out
    setattr(core,name,obs)
    try:cap=capture_training_sequence(core,case)
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
    actual=sum(b-a for a,b in rows)+(rows[0][0]-start if rows else 0)
    return cap,actual

def run(path,seed,arm):
    with tempfile.TemporaryDirectory(prefix="lane-main-subspace-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;train,test=inventory(core,seed);codec=verify_codec(core,path,{"old":(train,test)})
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps=[];receipts=[]
            for c in train:
                cap,ticks=capture_actual(core,c);caps.append(cap);receipts.append(dict(case=c.case_id,feature_sha256=data_sha256(cap.features),receipt_sha256=data_sha256(vars(cap)),actual_ticks=ticks,teacher_ticks=cap.physical_ticks,eventful=len(cap.features),eventless=cap.eventless_positions))
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner acquisition rollback mismatch")
            ridge=compute_projector_proposal(loop,tuple(caps))["candidate"];sub=SubspaceProjector(loop.d_features,loop.token_ids);w=sub.advance(loop,caps)
            report=sub.report()|dict(weight_bit_exact=torch.equal(w,ridge),weight_max_abs=float((w-ridge).abs().max()))
            loop.w_projector.copy_(ridge if arm=="ridge" else w)
            result=score_closed_loop(core,test,max_tokens=4)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final full owner restore mismatch")
            return dict(seed=seed,arm=arm,anchor=anchor,receipts=receipts,codec_exact=len(codec),report=report,rollout=result,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,1553,arm) for arm in ("ridge","subspace")]
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n")
    summary=dict(independent_acquisitions=sum(len(r["receipts"]) for r in rr),teacher_ticks=sum(x["actual_ticks"] for r in rr for x in r["receipts"]),teacher_eventful=sum(x["eventful"] for r in rr for x in r["receipts"]),feature_pairs_equal=sum(x["feature_sha256"]==y["feature_sha256"] for x,y in zip(rr[0]["receipts"],rr[1]["receipts"])),native_rollout_rows_equal=sum(x==y for x,y in zip(rr[0]["rollout"]["rows"],rr[1]["rollout"]["rows"])),fits=[r["report"] for r in rr],metrics={r["arm"]:{k:r["rollout"][k] for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")} for r in rr})
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
