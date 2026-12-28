#!/usr/bin/env python3
"""V173 matched old training-paraphrase teacher/free coverage in native protected projector."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,capture_on_policy,match_teacher
from ziwago.research.protected_projector_update import propose
from ziwago.organism.trainer_handoff import data_sha256
def inventory(core,seed):
    inv={};augment=[]
    for stage,colors,train,test in (("old",("red","blue"),("basket","ladle"),("rug","hammer")),("new",("green","white"),("cushion","drawer"),("sponge","satchel"))):
        groups=[]
        for split,words in (("train",train),("holdout",test)):
            rr=[]
            for obj in words:
                for color in colors:
                    p=f"The {obj} has a {color} stripe. Name the stripe color." if split=="train" else f"Look at the {color} mark on the {obj}. What is its color?"
                    target=tuple(core.encode_text(color))+(core.eos_token_id,);key=f"{seed}:{stage}:{split}:{obj}:{color}";rr.append(SequenceCase(key,key,p,stage+"_"+split,target))
                    if stage=="old" and split=="train":
                        ap=f"A {color} band is painted on the {obj}. Give the color of that band."
                        augment.append(SequenceCase(key+":augmentation",key,ap,"old_train",target))
            groups.append(tuple(rr))
        inv[stage]=tuple(groups)
    assert_disjoint_sequence_families(*(x for g in inv.values() for x in g))
    if {x.family_id for x in augment}&{x.family_id for g in inv.values() for x in g[1]}:raise RuntimeError("holdout family leakage")
    return inv,augment
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-protected-free-coverage-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;inv,augment=inventory(core,seed);codec=verify_codec(core,path,inv)
            codec+=verify_codec(core,path,{"augment":(tuple(augment),)})
            initial=loop.w_projector.clone();receipts=[];reports={};constraints={};matching=[]
            def teacher(c):
                a,r=capture_teacher_positions(core,c);receipts.append(dict(mode="teacher",case=c.case_id,n=len(a.features),receipt=r));return a,r
            def eval_w(name,w):
                loop.w_projector.copy_(w);reports[name]={s:score_closed_loop(core,inv[s][1],max_tokens=3) for s in ("old","new")}
            old=tuple(teacher(c)[0] for c in inv["old"][0]);old_w=compute_projector_proposal(loop,old)["candidate"];eval_w("old_fit",old_w)
            tt=[];ff=[]
            for c in augment:
                a,ra=teacher(c);b,rb=capture_on_policy(core,c,max_tokens=3);receipts.append(dict(mode="free",case=c.case_id,n=len(b.features),receipt=rb))
                t,p,common=match_teacher(a,ra["positions"],b,rb);matching.append(dict(case=c.case_id,matched=len(common)))
                if common:tt.append(t);ff.append(p)
            new=tuple(teacher(c)[0] for c in inv["new"][0]);z=torch.cat([c.features for c in new]);y=torch.cat([c.targets for c in new]);x=torch.cat([c.features for c in old])
            eval_w("cumulative",compute_projector_proposal(loop,old+new)["candidate"])
            arms={"protected_original":x}
            if tt:arms.update(protected_teacher_aug=torch.cat([x]+[c.features for c in tt]),protected_free_aug=torch.cat([x]+[c.features for c in ff]))
            for arm,p in arms.items():
                w,r=propose(old_w,p,z,y,tuple(loop.token_ids));constraints[arm]=r;eval_w(arm,w)
            loop.w_projector.copy_(initial)
            return dict(seed=seed,codec=codec,receipts=receipts,matching=matching,constraints=constraints,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in (3163,3167):
        r=run(a.assets,seed);runs.append(r);print(seed,r["matching"],flush=True);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    metrics={}
    for arm in sorted(set(a for r in runs for a in r["reports"])):
        for s in ("old","new"):
            rr=[x for r in runs if arm in r["reports"] for x in r["reports"][arm][s]["rows"]];metrics[f"{arm}:{s}"]=dict(n=len(rr),exact=sum(x["completed_exact"] for x in rr),first=sum(x["first_correct"] for x in rr),eos=sum(x["learned_eos"] for x in rr),physical_ticks=sum(x["physical_ticks"] for x in rr))
    s=dict(metrics=metrics,matched_old_aug_rows=sum(x["matched"] for r in runs for x in r["matching"]),teacher_ticks=sum(x["receipt"]["cost"]["physical_acquisition_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="teacher"),free_acquisition_ticks=sum(x["receipt"]["physical_acquisition_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="free"),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
