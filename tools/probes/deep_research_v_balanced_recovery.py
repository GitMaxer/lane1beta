#!/usr/bin/env python3
"""V134 EOS-balanced actual off-prefix rehearsal, matched label and row budget controls."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import TrainingCapture,SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.recovery_rehearsal import capture_recovery
from ziwago.research.balanced_recovery import mix_teacher_eos
from ziwago.organism.trainer_handoff import data_sha256
def inventory(core,seed):
    out={}
    for stage,colors,train,test in (("old",("red","blue"),("ticket","ribbon"),("trunk","note")),("new",("green","white"),("postcard","tag"),("frame","scarf"))):
        groups=[]
        for split,words in (("train",train),("holdout",test)):
            cases=[]
            for obj in words:
                for color in colors:
                    p=f"The {obj} has a {color} sticker. State the color. Correct a mistake before stopping." if split=="train" else f"There is a {color} mark on the {obj}. Give the color, correct an incorrect word, then stop."
                    target=tuple(core.encode_text(color))+(core.eos_token_id,)
                    if len(target)!=2:raise RuntimeError("not native one-token answer")
                    key=f"{seed}:{stage}:{split}:{obj}:{color}";cases.append(SequenceCase(key,key,p,stage+"_"+split,target))
            groups.append(tuple(cases))
        out[stage]=tuple(groups)
    assert_disjoint_sequence_families(*(x for g in out.values() for x in g));return out
def subset(c,n):
    return TrainingCapture(c.case_id,c.family_id,c.split,c.prefill_sha256,c.vocabulary,c.coordinates_sha256,c.features[:n],c.targets[:n],n,c.physical_ticks,0)
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-recovery-rehearsal-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases=inventory(core,seed);codec=verify_codec(core,path,cases);initial=loop.w_projector.clone();receipts=[];reports={}
            def teacher(c):
                a,r=capture_teacher_positions(core,c);receipts.append(dict(mode="teacher",case=c.case_id,n=len(a.features),receipt=r));return a
            def eval_w(name,w):
                loop.w_projector.copy_(w);reports[name]={s:score_closed_loop(core,cases[s][1],max_tokens=3) for s in ("old","new")}
            old=tuple(teacher(c) for c in cases["old"][0]);old_w=compute_projector_proposal(loop,old)["candidate"];eval_w("old_fit",old_w)
            ts=[];rs=[];hs=[];os=[];matches=[]
            for c in cases["new"][0]:
                t=teacher(c);r,rec=capture_recovery(core,c,max_tokens=3,limit=2);receipts.append(dict(mode="recovery",case=c.case_id,n=len(r.features),receipt=rec))
                n=min(len(t.features),len(r.features));f=mix_teacher_eos(t,r,rec,c.target_ids[0],core.eos_token_id,"first");o=mix_teacher_eos(t,r,rec,c.target_ids[0],core.eos_token_id,"off")
                valid=n==2 and f is not None and o is not None
                matches.append(dict(case=c.case_id,matched_rows=2 if valid else 0,off_prefix_in_matched=int(valid),balanced_eligible=valid))
                if valid:ts.append(subset(t,2));rs.append(subset(r,2));hs.append(f);os.append(o)
            if not ts:raise RuntimeError("no matched EOS-balanced actual observations")
            eval_w("teacher_matched",compute_projector_proposal(loop,old+tuple(ts))["candidate"])
            eval_w("recovery_matched",compute_projector_proposal(loop,old+tuple(rs))["candidate"])
            eval_w("hybrid_first_eos",compute_projector_proposal(loop,old+tuple(hs))["candidate"])
            eval_w("hybrid_off_eos",compute_projector_proposal(loop,old+tuple(os))["candidate"])
            loop.w_projector.copy_(initial)
            return dict(seed=seed,codec=codec,receipts=receipts,matches=matches,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in (2543,2549):
        r=run(a.assets,seed);runs.append(r);print(seed,r["matches"],flush=True)
        (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    metrics={}
    for arm in runs[0]["reports"]:
        for s in ("old","new"):
            rr=[x for r in runs for x in r["reports"][arm][s]["rows"]]
            def relaxed(x):
                ids=x["decision_ids"];return len(ids)>=2 and ids[-2]==x["expected_ids"][0] and ids[-1]==x["expected_ids"][-1] and x["learned_eos"] and not x["eventless_decisions"]
            metrics[f"{arm}:{s}"]=dict(n=len(rr),exact=sum(x["completed_exact"] for x in rr),first=sum(x["first_correct"] for x in rr),relaxed_last_answer=sum(relaxed(x) for x in rr),corrected_noncanonical=sum(relaxed(x) and not x["completed_exact"] for x in rr),eos=sum(x["learned_eos"] for x in rr),physical_ticks=sum(x["physical_ticks"] for x in rr))
    s=dict(metrics=metrics,matched_rows=sum(x["matched_rows"] for r in runs for x in r["matches"]),off_prefix_matched=sum(x["off_prefix_in_matched"] for r in runs for x in r["matches"]),teacher_ticks=sum(x["receipt"]["cost"]["physical_acquisition_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="teacher"),recovery_ticks=sum(x["receipt"]["actual_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="recovery"),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
