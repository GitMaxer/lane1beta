#!/usr/bin/env python3
"""V71 bounded FD covariance and full/projected cross on actual BPE receipts."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec,COLORS
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.subspace_projector import SubspaceProjector
from ziwago.research.fd_projector import FDProjector
from ziwago.organism.trainer_handoff import data_sha256
TRAIN=("At the start the light is {a}, at the finish it is {b}. Say the two colors.","A sign reads {a} on top and {b} below. Repeat top then bottom.","The belt shows {a}, followed by {b}. Read in sequence.")
HOLDOUT=("The signal changes from {a} into {b}. Name both colors in sequence.","Read the two marks: {a} before {b}. Repeat their order.")
def inventory(core,seed):
    out={};pairs=[]
    for stage,colors in COLORS.items():
        by=[]
        for split,templates in (("train",TRAIN),("holdout",HOLDOUT)):
            cases=[]
            for j,t in enumerate(templates):
                family=f"{seed}:{stage}:{split}:{j}";match=[]
                for orient in (0,1):
                    a,b=colors if orient==0 else colors[::-1];p=t.format(a=a,b=b);target=tuple(core.encode_text(f"{a} {b}"))+(core.eos_token_id,)
                    if len(target)!=3:raise RuntimeError("actual BPE target length")
                    match.append(SequenceCase(f"{family}:{orient}",family,p,stage+"_"+split,target))
                if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
                pairs.append(dict(stage=stage,split=split,ids=[c.case_id for c in match]));cases.extend(match)
            by.append(tuple(cases))
        out[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g))
    return out,pairs
@torch.no_grad()
def run(path,seed,inventory_type="colors"):
    with tempfile.TemporaryDirectory(prefix="lane-public-fd-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop
            if inventory_type=="materials":
                from tools.probes.deep_research_v_public_subspace_projector import inventory as materials_inventory
                cases,pairs=materials_inventory(core,seed)
            else:cases,pairs=inventory(core,seed)
            codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps=[];receipts=[]
            for stage in ("old","new"):
                for c in cases[stage][0]:
                    cap,r=capture_teacher_positions(core,c);caps.append(cap)
                    receipts.append(dict(stage=stage,case=c.case_id,eventful=len(cap.features),eventless=cap.eventless_positions,physical_acquisition_ticks=r["cost"]["physical_acquisition_ticks"],feature_sha256=data_sha256(cap.features),prefill_sha256=cap.prefill_sha256,targets=cap.targets.tolist()))
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("teacher rollback mismatch")
            try:ridge=compute_projector_proposal(loop,caps)["candidate"]
            except ValueError as err:
                if len({c.prefill_sha256 for c in caps})==len(caps):raise
                return dict(seed=seed,codec=codec,receipts=receipts,status="native_duplicate_prefill_abstain",reason=str(err),reports={},fits={},release_permitted=False)
            exact=SubspaceProjector(loop.d_features,loop.token_ids);exact_w=exact.advance(loop,caps)
            x=torch.cat([c.features for c in caps]).double();gram=x.T@x
            all_weights={"ridge":ridge};fits={"exact_subspace":exact.report()|dict(weight_bit_exact=torch.equal(exact_w,ridge),weight_max_abs=float((exact_w-ridge).abs().max()))}
            for cap in (8,16):
                f=FDProjector(loop.d_features,loop.token_ids,cap);f.advance(loop,caps)
                err=gram-f.b.T@f.b;eig=torch.linalg.eigvalsh((err+err.T)*.5)
                tolerance=1e-8*max(1.,float(gram.norm()))
                if float(eig[0])<-tolerance or float(eig[-1])>f.delta_sum+tolerance:raise RuntimeError("FD covariance bound failure")
                for projected in (False,True):
                    arm=f"fd{cap}_{'projected' if projected else 'full_cross'}";w=f.solve(project_cross=projected).to(ridge);all_weights[arm]=w
                    y=torch.cat([c.targets for c in caps]);idx=torch.tensor([loop.token_ids.index(t) for t in y.tolist()])
                    fits[arm]=f.report()|dict(covariance_min_eig=float(eig[0]),covariance_max_eig=float(eig[-1]),weight_max_abs=float((w-ridge).abs().max()),
                       teacher_score_delta=float(((x@w.double())-(x@ridge.double())).abs().max()),teacher_correct=int(((x@w.double()).argmax(1)==idx).sum()),teacher_n=len(y))
            reports={}
            for arm,w in all_weights.items():
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                rr={}
                for dom in ("old","new"):
                    g=score_closed_loop(core,cases[dom][1],max_tokens=4);by={r["case_id"]:r for r in g["rows"]}
                    g["both_pairs"]=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]==dom and p["split"]=="holdout")
                    rr[dom]=g
                reports[arm]=rr
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,receipts=receipts,status="completed",fits=fits,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1579,1583]);p.add_argument("--inventory",choices=("colors","materials"),default="colors");a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed,a.inventory);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,r["status"],{a:{k:v["exact"] for k,v in g.items()} for a,g in r["reports"].items()},flush=True)
    metrics={}
    for arm in ("ridge","fd8_full_cross","fd8_projected","fd16_full_cross","fd16_projected"):
        for dom in ("old","new"):
            g=[r["reports"][arm][dom] for r in runs if r["status"]=="completed"];metrics[f"{arm}:{dom}"]={k:sum(z[k] for z in g) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks","both_pairs")}
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts=dict(teacher_actual_ticks=sum(x["physical_acquisition_ticks"] for r in runs for x in r["receipts"]),teacher_eventful=sum(x["eventful"] for r in runs for x in r["receipts"]),teacher_eventless=sum(x["eventless"] for r in runs for x in r["receipts"]),codec_exact=sum(len(r["codec"]) for r in runs)),fits=[r["fits"] for r in runs],statuses=[r["status"] for r in runs]),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
