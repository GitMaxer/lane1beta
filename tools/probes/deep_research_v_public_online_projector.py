#!/usr/bin/env python3
"""V61 actual public GPT2 BPE multi-token native online readout."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec,COLORS
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.online_projector import OnlineProjector
from ziwago.organism.trainer_handoff import data_sha256
TRAIN=("First comes {a}; next comes {b}. Repeat both colors in order.","The signal begins with {a}, followed by {b}. Name both in order.")
HOLDOUT=("Read {a} then {b}. What is the ordered color sequence?","A flag shows {a} before {b}. Say the two colors in order.")
ARMS=("ridge","delta_full","delta_quarter","rls")
def inventory(core,seed):
    out={};pairs=[]
    for stage,colors in COLORS.items():
        by=[]
        for split,templates in (("train",TRAIN),("holdout",HOLDOUT)):
            cases=[]
            for j,t in enumerate(templates):
                family=f"{seed}:{stage}:{split}:{j}";match=[]
                for orient in (0,1):
                    a,b=colors if orient==0 else colors[::-1]
                    prompt=t.format(a=a,b=b);target=tuple(core.encode_text(f"{a} {b}"))+(core.eos_token_id,)
                    if len(target)!=3:raise RuntimeError("two actual BPE tokens plus EOS required")
                    c=SequenceCase(f"{family}:{orient}",family,prompt,stage+"_"+split,target);cases.append(c);match.append(c)
                if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
                pairs.append(dict(stage=stage,split=split,ids=[c.case_id for c in match]))
            by.append(tuple(cases))
        out[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g))
    return out,pairs
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-public-online-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps={};receipts=[];reports={};fit_reports={}
            # A common actual training-only acquisition set, captured at
            # identical initial owner/projector; no cross-path test reuse.
            for stage in ("old","new"):
                captures=[]
                for c in cases[stage][0]:
                    cap,r=capture_teacher_positions(core,c);captures.append(cap)
                    receipts.append(dict(stage=stage,case=c.case_id,eventful=len(cap.features),eventless=cap.eventless_positions,physical_acquisition_ticks=r["cost"]["physical_acquisition_ticks"],physical_teacher_ticks=r["cost"]["teacher_ticks"],feature_sha256=data_sha256(cap.features),targets=cap.targets.tolist()))
                caps[stage]=tuple(captures)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("teacher owner rollback mismatch")
            online={a:OnlineProjector(loop.d_features,loop.token_ids,"rls" if a=="rls" else "delta",eta=.25 if a=="delta_quarter" else 1.) for a in ARMS if a!="ridge"}
            for arm in ARMS:
                reports[arm]={};fit_reports[arm]={}
                for stage in ("old","new"):
                    core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop
                    train=caps["old"] if stage=="old" else caps["old"]+caps["new"]
                    ridge=compute_projector_proposal(loop,train)["candidate"]
                    w=ridge if arm=="ridge" else online[arm].advance(loop,caps[stage])
                    fit_reports[arm][stage]=dict(max_abs_delta_vs_ridge=float((w-ridge).abs().max()),projector_sha256=data_sha256(w),state_bytes=w.numel()*w.element_size() if arm=="ridge" else online[arm].state_bytes(),observations=sum(len(c.features) for c in train))
                    loop.w_projector.copy_(w)
                    report={}
                    for domain in (("old",) if stage=="old" else ("old","new")):
                        g=score_closed_loop(core,cases[domain][1],max_tokens=4);by={r["case_id"]:r for r in g["rows"]}
                        g["both_pairs"]=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]==domain and p["split"]=="holdout")
                        report[domain]=g
                    reports[arm][stage]=report
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,registered_vocab=loop.token_ids,pairs=pairs,receipts=receipts,reports=reports,fit_reports=fit_reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1433,1439]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{arm:{k:{dom:g["exact"] for dom,g in v.items()} for k,v in stages.items()} for arm,stages in r["reports"].items()},flush=True)
    metrics={}
    for arm in ARMS:
        for stage in ("old","new"):
            for dom in (("old",) if stage=="old" else ("old","new")):
                g=[r["reports"][arm][stage][dom] for r in runs]
                metrics[f"{arm}:{stage}:{dom}"]={k:sum(z[k] for z in g) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks","both_pairs")}
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts=dict(teacher_actual_ticks=sum(x["physical_acquisition_ticks"] for r in runs for x in r["receipts"]),teacher_eventful=sum(x["eventful"] for r in runs for x in r["receipts"]),teacher_eventless=sum(x["eventless"] for r in runs for x in r["receipts"]),codec_exact=sum(len(r["codec"]) for r in runs)),fit_reports=[r["fit_reports"] for r in runs]),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
