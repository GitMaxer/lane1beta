#!/usr/bin/env python3
"""V38 actual native returned pole focus on paired public BPE role task."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_public_roles import inventory,pair_counts
from tools.probes.deep_research_v_ordered_public_pole import observe_query
from ziwago.research.pole_anchor_focus import observe_pole_focus
from ziwago.research.active_coverage import capture_with_cost
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256

ARMS=("native","focus","angle_sham")

def linked(focus,query):
    if len(focus)!=1 or len(query)!=1:raise RuntimeError("expected actual single native query/pole call")
    f=focus[0];q=query[0]
    if f["pole_count"]==1 and f["sent_pole_sha256"]!=q["q_sha256"]:raise RuntimeError("sent focus did not reach actual prepared query")
    return dict(pole=f,query=q)

@torch.no_grad()
def run(path,seed,train_count=2,holdout_count=2):
    with tempfile.TemporaryDirectory(prefix="lane-pole-focus-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed,train_count,holdout_count)
            train,heldout=cases["old"];initial=core.export_runtime_state();anchor=data_sha256(initial)
            reports={};receipts=[]
            for arm in ARMS:
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("unequal arm initial owner")
                caps=[]
                for c in train:
                    with observe_pole_focus(core,c.prompt,arm) as rr,observe_query(core) as qq:
                        cap,cost=capture_with_cost(core,c,query_preparation_mode="native")
                    proof=linked(rr,qq);caps.append(cap)
                    receipts.append(dict(arm=arm,case=c.case_id,stage="teacher",cost=cost,**proof,
                        eventful=len(cap.features),positions=cap.observed_positions,feature_sha256=data_sha256(cap.features)))
                if not any(len(c.features) for c in caps):raise RuntimeError("no eventful teaching arm")
                w=compute_projector_proposal(loop,tuple(caps))["candidate"];loop.w_projector.copy_(w)
                rows=[]
                for c in heldout:
                    with observe_pole_focus(core,c.prompt,arm) as rr,observe_query(core) as qq:
                        g=score_closed_loop(core,(c,),max_tokens=3)
                    proof=linked(rr,qq)
                    rows.extend(g["rows"]);receipts.append(dict(arm=arm,case=c.case_id,stage="free",**proof,
                        cost={"physical_free_ticks":g["physical_ticks"]},exact=g["exact"]))
                reports[arm]={"old":dict(rows=rows,cases=len(rows),exact=sum(r["completed_exact"] for r in rows),
                    first_correct=sum(r["first_correct"] for r in rows),learned_eos=sum(r["learned_eos"] for r in rows),
                    eventless=sum(bool(r["eventless_decisions"]) for r in rows),physical_ticks=sum(r["physical_ticks"] for r in rows))}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final full owner restore mismatch")
            return dict(seed=seed,reports=reports,pair_reports={a:pair_counts(g,pairs) for a,g in reports.items()},receipts=receipts,release_permitted=False)
        finally:core.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[881,883]);p.add_argument("--train-count",type=int,default=2)
    p.add_argument("--holdout-count",type=int,default=2);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed,a.train_count,a.holdout_count);runs.append(r)
        (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{arm:(v["old"]["exact"],r["pair_reports"][arm]["old"]["both_exact"]) for arm,v in r["reports"].items()},flush=True)
    summary={}
    for arm in ARMS:
        rr=[x for r in runs for x in r["receipts"] if x["arm"]==arm]
        summary[arm]=dict(**{k:sum(r["reports"][arm]["old"][k] for r in runs) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")},
            **{k:sum(r["pair_reports"][arm]["old"][k] for r in runs) for k in ("pairs","both_exact","invariant_first")},
            teacher_actual_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rr if r["stage"]=="teacher"),
            single_poles=sum(x["pole"]["pole_count"]==1 for x in rr),applied=sum(x["pole"]["status"]=="applied" for x in rr),
            abstained=sum(x["pole"]["status"].startswith("abstain") for x in rr))
    (d/"summary.json").write_text(json.dumps(dict(seeds=a.seeds,metrics=summary,release_permitted=False),indent=2)+"\n")
if __name__=="__main__":main()
