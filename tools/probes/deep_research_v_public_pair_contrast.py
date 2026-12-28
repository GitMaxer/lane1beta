#!/usr/bin/env python3
"""V64 pair-difference training loss on native public-BPE actual trajectories."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec,COLORS
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.pair_contrast_projector import fit_contrast
from ziwago.organism.trainer_handoff import data_sha256
TRAIN=("The arrow goes from {a} to {b}. State the colors from start to finish.","The path begins at {a} and ends at {b}. Repeat the colors in order.")
HOLDOUT=("Follow {a} toward {b}. Which colors in sequence?","A route runs from {a} toward {b}. Name both ends in order.")
ARMS=("ridge","pair_contrast","sham_contrast")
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
                    if len(target)!=3:raise RuntimeError("two actual BPE tokens plus EOS")
                    c=SequenceCase(f"{family}:{orient}",family,p,stage+"_"+split,target);cases.append(c);match.append(c)
                if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
                pairs.append(dict(stage=stage,split=split,ids=[c.case_id for c in match]))
            by.append(tuple(cases))
        out[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g))
    return out,pairs
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-public-pair-loss-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps={};receipts=[];locations={};xs=[];ys=[];fit_reports={};reports={}
            for stage in ("old","new"):
                captures=[]
                for c in cases[stage][0]:
                    cap,r=capture_teacher_positions(core,c);captures.append(cap)
                    live=list(r["positions"])
                    if len(live)!=len(cap.features):raise RuntimeError("eventful position receipt mismatch")
                    locations[c.case_id]={pos:len(xs)+j for j,pos in enumerate(live)};xs.extend(cap.features);ys.extend(cap.targets.tolist())
                    receipts.append(dict(stage=stage,case=c.case_id,eventful=len(cap.features),eventless=cap.eventless_positions,physical_acquisition_ticks=r["cost"]["physical_acquisition_ticks"],feature_sha256=data_sha256(cap.features),prefill_sha256=cap.prefill_sha256,targets=cap.targets.tolist()))
                caps[stage]=tuple(captures)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("teacher rollback mismatch")
            x=torch.stack(xs);y=torch.tensor(ys,dtype=torch.long)
            target_pairs=[];sham=[]
            for stage in ("old","new"):
                pp=[p["ids"] for p in pairs if p["stage"]==stage and p["split"]=="train"]
                for j,(a,b) in enumerate(pp):
                    alt=pp[(j+1)%len(pp)][1]
                    for pos in (0,1,2):
                        if pos in locations[a] and pos in locations[b] and pos in locations[alt]:
                            target_pairs.append((locations[a][pos],locations[b][pos]));sham.append((locations[a][pos],locations[alt][pos]))
            if not target_pairs or len(target_pairs)!=len(sham):raise RuntimeError("matched contrast pairs missing")
            if any(not torch.equal(y[list(a)],y[list(b)]) for a,b in zip(target_pairs,sham)):raise RuntimeError("sham target-difference dose mismatch")
            duplicate_groups={}
            for rec in receipts:duplicate_groups.setdefault(rec["prefill_sha256"],[]).append(rec["case"])
            duplicate_groups={k:v for k,v in duplicate_groups.items() if len(v)>1}
            try:ridge=compute_projector_proposal(loop,caps["old"]+caps["new"])["candidate"]
            except ValueError as err:
                if not duplicate_groups:raise
                # Preserve native rejection. Pair feature differences can
                # diagnose collision but not authorize a fabricated receipt.
                diag=[dict(left=a,right=b,feature_norm=float((x[a]-x[b]).norm()),target_equal=int(y[a])==int(y[b])) for a,b in target_pairs]
                return dict(seed=seed,codec=codec,registered_vocab=loop.token_ids,pairs=pairs,receipts=receipts,reports={},fit_reports={},status="native_duplicate_prefill_abstain",reason=str(err),duplicate_groups=duplicate_groups,contrast_diagnostic=diag,release_permitted=False)
            check,_=fit_contrast(x,y,list(loop.token_ids),[],strength=0.)
            if not torch.allclose(check.to(ridge),ridge,atol=1e-5,rtol=0):raise RuntimeError("baseline dense objective mismatch")
            for arm,pp in (("ridge",[]),("pair_contrast",target_pairs),("sham_contrast",sham)):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop
                candidate,diff=fit_contrast(x,y,list(loop.token_ids),pp,strength=4.)
                w=ridge if arm=="ridge" else candidate.to(ridge);loop.w_projector.copy_(w)
                fit_reports[arm]=dict(derived_pair_rows=len(pp),differences=diff,weight_norm=float(w.norm()),teacher_exact=int(((x.to(w)@w).argmax(1)==torch.tensor([list(loop.token_ids).index(t) for t in y.tolist()])).sum()),teacher_n=len(y))
                rr={}
                for dom in ("old","new"):
                    g=score_closed_loop(core,cases[dom][1],max_tokens=4);by={r["case_id"]:r for r in g["rows"]}
                    g["both_pairs"]=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]==dom and p["split"]=="holdout")
                    rr[dom]=g
                reports[arm]=rr
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,registered_vocab=loop.token_ids,pairs=pairs,receipts=receipts,reports=reports,fit_reports=fit_reports,status="completed",release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1483,1487]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,r["status"],{arm:{k:v["exact"] for k,v in g.items()} for arm,g in r["reports"].items()},flush=True)
    metrics={}
    for arm in ARMS:
        for dom in ("old","new"):
            g=[r["reports"][arm][dom] for r in runs if r["status"]=="completed"]
            metrics[f"{arm}:{dom}"]={k:sum(z[k] for z in g) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks","both_pairs")}
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts=dict(teacher_actual_ticks=sum(x["physical_acquisition_ticks"] for r in runs for x in r["receipts"]),teacher_eventful=sum(x["eventful"] for r in runs for x in r["receipts"]),teacher_eventless=sum(x["eventless"] for r in runs for x in r["receipts"]),codec_exact=sum(len(r["codec"]) for r in runs)),fit_reports=[r["fit_reports"] for r in runs],statuses=[r["status"] for r in runs],duplicate_groups=[r.get("duplicate_groups",{}) for r in runs]),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
