#!/usr/bin/env python3
"""V78 causal actual physical chunk trajectories, reverse and repeated controls."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_fd_projector import inventory
from tools.probes.deep_research_v_ordered_public_pole import observe_query
from ziwago.research.ordered_physical_prefill import observe_chunk_prepare
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("native","repeated","ordered","reversed")
def linked(rows,query):
    if len(rows)!=1 or len(query)!=1 or rows[0]["native_q_sha256"]!=query[0]["q_sha256"]:raise RuntimeError("actual native final query changed")
    return dict(prep=rows[0],query=query[0])

@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-ordered-physical-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            tr,te=cases["old"];initial=core.export_runtime_state();anchor=data_sha256(initial);reports={};receipts=[]
            for arm in ARMS:
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop
                caps=[]
                for c in tr:
                    with observe_chunk_prepare(core,c.prompt,arm) as rr,observe_query(core) as qq:
                        cap,r=capture_teacher_positions(core,c)
                    caps.append(cap)
                    receipts.append(dict(arm=arm,case=c.case_id,stage="teacher",cost=r["cost"],prefill_sha256=cap.prefill_sha256,feature_sha256=data_sha256(cap.features),first_feature=cap.features[0].tolist() if len(cap.features) else None,**linked(rr,qq)))
                try:w=compute_projector_proposal(loop,caps)["candidate"]
                except ValueError as err:
                    if len({c.prefill_sha256 for c in caps})==len(caps):raise
                    reports[arm]=dict(status="native_duplicate_prefill_abstain",reason=str(err));continue
                loop.w_projector.copy_(w);results=[]
                for c in te:
                    with observe_chunk_prepare(core,c.prompt,arm) as rr,observe_query(core) as qq:
                        g=score_closed_loop(core,(c,),max_tokens=4)
                    results.extend(g["rows"]);receipts.append(dict(arm=arm,case=c.case_id,stage="free",cost=dict(physical_free_ticks=g["physical_ticks"]),**linked(rr,qq)))
                by={r["case_id"]:r for r in results}
                reports[arm]=dict(status="completed",rows=results,cases=len(results),exact=sum(r["completed_exact"] for r in results),first_correct=sum(r["first_correct"] for r in results),both_pairs=sum(all(by[i]["completed_exact"] for i in p["ids"]) for p in pairs if p["stage"]=="old" and p["split"]=="holdout"))
            # Same original q and CA3 IDs across arms; order/reverse share vector sets.
            for c in tr:
                by={r["arm"]:r for r in receipts if r["case"]==c.case_id and r["stage"]=="teacher"}
                if len({r["prep"]["native_q_sha256"] for r in by.values()})!=1:raise RuntimeError("query changed across arms")
                a=by["ordered"]["prep"];b=by["reversed"]["prep"]
                if a["sent_poles"][1:-1]!=b["sent_poles"][1:-1][::-1] or a["actual_prep_ticks"]!=b["actual_prep_ticks"]:raise RuntimeError("unequal reverse control")
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,reports=reports,receipts=receipts,pairs=pairs,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1693,1697]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{arm:{k:v for k,v in x.items() if k!="rows"} for arm,x in r["reports"].items()},flush=True)
    summary={}
    for arm in ARMS:
        rr=[r["reports"][arm] for r in runs];rec=[x for r in runs for x in r["receipts"] if x["arm"]==arm]
        summary[arm]=dict(status=[r["status"] for r in rr],teacher_ticks=sum(x["cost"]["physical_acquisition_ticks"] for x in rec if x["stage"]=="teacher"),free_ticks=sum(x["cost"]["physical_free_ticks"] for x in rec if x["stage"]=="free"),**{k:sum(r.get(k,0) for r in rr) for k in ("cases","exact","first_correct","both_pairs")})
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
