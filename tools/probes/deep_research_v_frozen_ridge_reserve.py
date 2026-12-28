#!/usr/bin/env python3
"""V93 heldout novel template families, frozen ridge regularization reserve."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from collections import Counter
from tools.probes.deep_research_v_public_subspace_projector import MATERIALS
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.ridge_validation import solve,gcv,group_validate
from ziwago.organism.trainer_handoff import data_sha256
TRAIN=("The outer coating is {a}, the inner coating is {b}. State outer then inner.","The first parcel contains {a}, the second parcel contains {b}. List both materials.","A frame has {a} at its front and {b} at its back. Name front then back.")
HOLDOUT=("The lid is made of {a}; the base is made of {b}. Say lid then base.","Name the two substances in order: start with {a} and end with {b}.")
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
                    if len(target)!=3:raise RuntimeError("actual BPE target length")
                    match.append(SequenceCase(f"{family}:{orient}",family,p,stage+"_"+split,target))
                if Counter(core.encode_text(match[0].prompt))!=Counter(core.encode_text(match[1].prompt)):raise RuntimeError("matched BPE bag mismatch")
                pairs.append(dict(stage=stage,split=split,ids=[c.case_id for c in match]));cases.extend(match)
            by.append(tuple(cases))
        out[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g))
    return out,pairs
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-ridge-validation-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps=[];positions=[];groups=[];receipts=[]
            for c in cases["old"][0]:
                cap,r=capture_teacher_positions(core,c);caps.append(cap);ps=r["positions"]
                positions.extend(ps);groups.extend([c.family_id]*len(ps))
                receipts.append(dict(case=c.case_id,prefill_sha256=cap.prefill_sha256,feature_sha256=data_sha256(cap.features),ticks=r["cost"]["physical_acquisition_ticks"],positions=ps))
            try:ridge=compute_projector_proposal(loop,caps)["candidate"]
            except ValueError as err:
                if len({c.prefill_sha256 for c in caps})==len(caps):raise
                return dict(seed=seed,status="native_duplicate_guard",reason=str(err),receipts=receipts,codec=codec,reports={},release_permitted=False)
            x=torch.cat([c.features for c in caps]);t=torch.cat([c.targets for c in caps]);idx=torch.tensor([loop.token_ids.index(i) for i in t.tolist()])
            y=torch.nn.functional.one_hot(idx,len(loop.token_ids)).double()-1/len(loop.token_ids);pos=torch.tensor(positions)
            candidates={"native_ridge":ridge,"frozen_ridge10":compute_projector_proposal(loop,caps,ridge=10.)["candidate"],"frozen_ridge01":compute_projector_proposal(loop,caps,ridge=.1)["candidate"]}
            reports={}
            for arm,w in candidates.items():
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                g0=score_closed_loop(core,cases["old"][1],max_tokens=4)
                by={r["case_id"]:r for r in g0["rows"]}
                g0["both_pairs"]=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]=="old" and p["split"]=="holdout")
                reports[arm]=g0
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner rollback mismatch")
            return dict(seed=seed,status="completed",codec=codec,receipts=receipts,teacher_rows=len(x),dual_baseline_delta=float((solve(x,y,.001).to(ridge)-ridge).abs().max()),reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1889,1901]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,r["status"],{k:v["exact"] for k,v in r["reports"].items()},flush=True)
    s={a:{k:sum(r["reports"][a][k] for r in runs if a in r["reports"]) for k in ("cases","exact","first_correct","learned_eos","both_pairs","physical_ticks")} for a in ("native_ridge","frozen_ridge10","frozen_ridge01")}
    (d/"summary.json").write_text(json.dumps(dict(metrics=s,teacher_ticks=sum(x["ticks"] for r in runs for x in r["receipts"]),models=[{k:r[k] for k in ("seed","status","gcv","family_position","dual_baseline_delta") if k in r} for r in runs]),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
