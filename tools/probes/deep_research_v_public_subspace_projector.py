#!/usr/bin/env python3
"""V62 actual native low-rank readout statistics, physical free transfer."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.subspace_projector import SubspaceProjector
from ziwago.organism.trainer_handoff import data_sha256
MATERIALS={"old":("copper","silver"),"new":("gold","stone")}
TRAIN=("The outer layer is {a}; the inner layer is {b}. State outer then inner.","The first sample is {a}, the second sample is {b}. List the materials in order.","A tray contains {a} followed by {b}. Say their ordered names.")
HOLDOUT=("The cabinet has {a} outside and {b} inside. Which materials in that order?","Inspect {a} before {b}. Repeat the first and second material.")
def inventory(core,seed):
    out={};pairs=[]
    for stage,words in MATERIALS.items():
        by=[]
        for split,templates in (("train",TRAIN),("holdout",HOLDOUT)):
            cases=[]
            for j,t in enumerate(templates):
                family=f"{seed}:{stage}:{split}:{j}";match=[]
                for orient in (0,1):
                    a,b=words if orient==0 else words[::-1];p=t.format(a=a,b=b);target=tuple(core.encode_text(f"{a} {b}"))+(core.eos_token_id,)
                    if len(target)!=3:raise RuntimeError("material target requires two actual BPE tokens")
                    c=SequenceCase(f"{family}:{orient}",family,p,stage+"_"+split,target);cases.append(c);match.append(c)
                if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
                pairs.append(dict(stage=stage,split=split,ids=[c.case_id for c in match]))
            by.append(tuple(cases))
        out[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g))
    return out,pairs
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-public-subspace-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps={};receipts=[];reports={};fit_reports={}
            for stage in ("old","new"):
                captures=[]
                for c in cases[stage][0]:
                    cap,r=capture_teacher_positions(core,c);captures.append(cap)
                    receipts.append(dict(stage=stage,case=c.case_id,eventful=len(cap.features),eventless=cap.eventless_positions,physical_acquisition_ticks=r["cost"]["physical_acquisition_ticks"],physical_teacher_ticks=r["cost"]["teacher_ticks"],feature_sha256=data_sha256(cap.features),targets=cap.targets.tolist()))
                caps[stage]=tuple(captures)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("teacher rollback mismatch")
            sub=SubspaceProjector(loop.d_features,loop.token_ids)
            for stage in ("old","new"):
                train=caps["old"] if stage=="old" else caps["old"]+caps["new"]
                ridge=compute_projector_proposal(loop,train)["candidate"];w=sub.advance(loop,caps[stage])
                x=torch.cat([c.features for c in train]).to(w)
                fit_reports[stage]=sub.report()|dict(weight_max_abs=float((w-ridge).abs().max()),weight_bit_exact=torch.equal(w,ridge),
                    teacher_logits_max_abs=float(((x@w)-(x@ridge)).abs().max()),teacher_argmax_equal=int(((x@w).argmax(1)==(x@ridge).argmax(1)).sum()),teacher_rows=len(x))
                reports[stage]={}
                for arm,weight in (("ridge",ridge),("subspace",w)):
                    core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(weight)
                    rr={}
                    for dom in (("old",) if stage=="old" else ("old","new")):
                        g=score_closed_loop(core,cases[dom][1],max_tokens=4);by={r["case_id"]:r for r in g["rows"]}
                        g["both_pairs"]=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]==dom and p["split"]=="holdout")
                        rr[dom]=g
                    reports[stage][arm]=rr
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,registered_vocab=loop.token_ids,pairs=pairs,receipts=receipts,reports=reports,fit_reports=fit_reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1447,1451]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,r["fit_reports"],flush=True)
    metrics={}
    for arm in ("ridge","subspace"):
        for stage in ("old","new"):
            for dom in (("old",) if stage=="old" else ("old","new")):
                g=[r["reports"][stage][arm][dom] for r in runs]
                metrics[f"{arm}:{stage}:{dom}"]={k:sum(z[k] for z in g) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks","both_pairs")}
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts=dict(teacher_actual_ticks=sum(x["physical_acquisition_ticks"] for r in runs for x in r["receipts"]),teacher_eventful=sum(x["eventful"] for r in runs for x in r["receipts"]),teacher_eventless=sum(x["eventless"] for r in runs for x in r["receipts"]),codec_exact=sum(len(r["codec"]) for r in runs)),fit_reports=[r["fit_reports"] for r in runs]),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
