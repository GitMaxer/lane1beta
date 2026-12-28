#!/usr/bin/env python3
"""V29 full native public BPE ordered-role transfer, independent on-policy receipts."""
from __future__ import annotations
import argparse,json,sys,tempfile
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec,COLORS
from ziwago.research.native_continual import SequenceCase,assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,capture_on_policy,match_teacher
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256

TRAIN=(("cup","book"),("lamp","chair"),("plate","box"))
HOLDOUT=(("bowl","coat"),("vase","bag"))


def inventory(core,seed,train_count=2,holdout_count=2):
    if not 1<=train_count<=len(TRAIN) or not 1<=holdout_count<=len(HOLDOUT):raise ValueError("bounded family count")
    result={};matched=[]
    for stage,colors in COLORS.items():
        by=[]
        for split,objects in (("train",TRAIN[:train_count]),("holdout",HOLDOUT[:holdout_count])):
            cases=[]
            for n,pair in enumerate(objects):
                family=f"{seed}:{stage}:{split}:{n}"
                for role,obj in enumerate(pair):
                    pair_cases=[]
                    for orientation in (0,1):
                        a,b=colors if orientation==0 else colors[::-1]
                        x,y=pair
                        if split=="train":
                            prompt=f"The {a} {x} is beside the {b} {y}. What color is the {obj}?"
                        elif n==0:
                            prompt=f"A {a} {x} rests beside a {b} {y}. Name the color of the {obj}."
                        else:
                            prompt=f"Look at the {a} {x} and the {b} {y}. Which color describes the {obj}?"
                        color=(a,b)[role];target=tuple(core.encode_text(color))+(core.eos_token_id,)
                        if len(target)!=2:raise RuntimeError("role target must have one real BPE token then EOS")
                        item=SequenceCase(f"{family}:{role}:{orientation}",family,prompt,stage+"_"+split,target)
                        cases.append(item);pair_cases.append(item)
                    left,right=pair_cases
                    if Counter(core.encode_text(left.prompt))!=Counter(core.encode_text(right.prompt)) or left.target_ids==right.target_ids:
                        raise RuntimeError("role swap must preserve exact BPE bag and change target")
                    matched.append(dict(stage=stage,split=split,family=family,role=role,ids=(left.case_id,right.case_id),
                                        target_ids=[left.target_ids,right.target_ids]))
            by.append(tuple(cases))
        result[stage]=tuple(by)
    assert_disjoint_sequence_families(*(x for group in result.values() for x in group))
    return result,matched


def capture_info(c,r):
    return dict(case=c.case_id,targets=c.targets.tolist(),positions=c.observed_positions,eventless=c.eventless_positions,
                feature_sha256=data_sha256(c.features),receipt=r)


def pair_counts(groups,pairs):
    out={}
    for s,g in groups.items():
        by={r["case_id"]:r for r in g["rows"]}
        p=[p for p in pairs if p["stage"]==s and p["split"]=="holdout"]
        out[s]=dict(pairs=len(p),both_exact=sum(all(by[x]["completed_exact"] for x in z["ids"]) for z in p),
                    invariant_first=sum(len(by[z["ids"][0]]["decision_ids"])>0 and len(by[z["ids"][1]]["decision_ids"])>0 and
                        by[z["ids"][0]]["decision_ids"][0]==by[z["ids"][1]]["decision_ids"][0] for z in p))
    return out


@torch.no_grad()
def run(path,seed,train_count,holdout_count):
    with tempfile.TemporaryDirectory(prefix="lane-public-role-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed,train_count,holdout_count)
            codec=verify_codec(core,path,cases)
            reports={};receipts=[];matching=[];arm_status={}
            def teacher(case):
                c,r=capture_teacher_positions(core,case);receipts.append(dict(mode="teacher",**capture_info(c,r)));return c,r
            def eval_w(name,w,stages=("old","new")):
                loop.w_projector.copy_(w)
                reports[name]={s:score_closed_loop(core,cases[s][1],max_tokens=3) for s in stages}
            initial=loop.w_projector.clone()
            eval_w("untrained",initial)
            old=tuple(teacher(c)[0] for c in cases["old"][0])
            old_w=compute_projector_proposal(loop,old)["candidate"]
            compact=advance_compact_projector(loop,old)
            if not torch.equal(old_w,compact["candidate"]):raise RuntimeError("compact old mismatch")
            eval_w("old_fit",old_w,("old",))
            # Teacher and free paths independently executed from old W.
            new=[];matched_teacher=[];matched_free=[]
            for case in cases["new"][0]:
                tc,tr=teacher(case)
                pc,pr=capture_on_policy(core,case,max_tokens=2)
                receipts.append(dict(mode="independent_free",**capture_info(pc,pr)));new.append(tc)
                t,p,common=match_teacher(tc,tr["positions"],pc,pr)
                matching.append(dict(case=case.case_id,common_positions=common,teacher_eventful=len(tc.features),free_prefix_eventful=len(pc.features),
                                     matched_features_equal=bool(t is not None and torch.equal(t.features,p.features)),
                                     teacher_cost=tr["cost"]["physical_acquisition_ticks"],free_cost=pr["physical_acquisition_ticks"]))
                if t is not None:matched_teacher.append(t);matched_free.append(p)
            new=tuple(new)
            cumulative=compute_projector_proposal(loop,old+new)["candidate"]
            folded=advance_compact_projector(loop,new,prior=compact["state"],expected_prior_sha256=compact["state_sha256"])
            if not torch.equal(cumulative,folded["candidate"]):raise RuntimeError("compact cumulative mismatch")
            arms={"new_only":compute_projector_proposal(loop,new)["candidate"],"cumulative":cumulative}
            try:
                protected=compute_projector_proposal(loop,new,previous=old_w,protected=old)
                arms["protected"]=protected["candidate"];arm_status["protected"]=dict(status="proposed",retention=protected["retention"])
            except RuntimeError as err:
                arms["protected"]=old_w;arm_status["protected"]=dict(status="constraint_abstain",reason=str(err))
            if matched_teacher:
                arms["matched_teacher"]=compute_projector_proposal(loop,old+tuple(matched_teacher))["candidate"]
                arms["matched_free"]=compute_projector_proposal(loop,old+tuple(matched_free))["candidate"]
            else:arm_status["matched"]=dict(status="no_common_eventful_labels")
            for name,w in arms.items():
                eval_w(name,w)
                arm_status.setdefault(name,dict(status="proposed"))
                arm_status[name]["projector_sha256"]=data_sha256(w)
            loop.w_projector.copy_(initial)
            return dict(seed=seed,codec=codec,registered_vocab=loop.token_ids,paired_inventory=pairs,
                        receipts=receipts,matching=matching,reports=reports,arm_status=arm_status,
                        pair_reports={a:pair_counts(g,pairs) for a,g in reports.items()},release_permitted=False)
        finally:core.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[751,757,761]);p.add_argument("--train-count",type=int,default=2)
    p.add_argument("--holdout-count",type=int,default=2);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed,a.train_count,a.holdout_count);runs.append(r)
        (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{arm:{k:(v["exact"],r["pair_reports"][arm][k]["both_exact"]) for k,v in g.items()} for arm,g in r["reports"].items()},flush=True)
    summary={}
    for arm in runs[0]["reports"]:
        summary[arm]={s:{**{k:sum(r["reports"][arm][s][k] for r in runs) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")},
                         **{k:sum(r["pair_reports"][arm][s][k] for r in runs) for k in ("pairs","both_exact","invariant_first")}}
                      for s in runs[0]["reports"][arm]}
    (d/"summary.json").write_text(json.dumps(dict(seeds=a.seeds,metrics=summary,
        teacher_actual_ticks=sum(x["receipt"]["cost"]["physical_acquisition_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="teacher"),
        teacher_distribution_ticks=sum(x["receipt"]["cost"]["teacher_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="teacher"),
        free_acquisition_ticks=sum(x["receipt"]["physical_acquisition_ticks"] for r in runs for x in r["receipts"] if x["mode"]=="independent_free"),
        matched_labels=sum(len(x["common_positions"]) for r in runs for x in r["matching"]),
        free_observed_labels=sum(x["free_prefix_eventful"] for r in runs for x in r["matching"]),
        teacher_new_labels=sum(x["teacher_eventful"] for r in runs for x in r["matching"]),
        feature_equal_pairs=sum(x["matched_features_equal"] for r in runs for x in r["matching"]),release_permitted=False),indent=2)+"\n")
if __name__=="__main__":main()
