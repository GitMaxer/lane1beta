"""V34 same as V32, using read-only actual selection prediction, one real window."""
from __future__ import annotations
import argparse,csv,json
from collections import Counter
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .sleep_panel_v31 import fixture,score
from .sleep_priority_v32 import priority,ARMS
from .sleep_preview_v34 import preview_current_seeded,execute_selected_current


@torch.no_grad()
def run(seed,windows_count=12):
    core,journal,fixtures=fixture(seed);saved=core.export_runtime_state();before=data_sha256(saved)
    rows=[];scores=[];selected_baseline=None
    for arm in ARMS:
        core.load_runtime_state(saved,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("unequal initial owner")
        scores.extend(score(core,journal,fixtures,seed,arm,"before"))
        counts=Counter();selections=[]
        for t in range(windows_count):
            receipt=preview_current_seeded(core,journal,valid_at=1,known_at=2)
            eligible=list(receipt.current_ids);td={eid:abs(w) for eid,w in receipt.td_weights if eid in eligible}
            if arm=="td":
                chosen=max(eligible,key=lambda i:(td[i],-i))
                _,values,changed=priority(core,journal,eligible,counts,seed,t,"random0")
            else:chosen,values,changed=priority(core,journal,eligible,counts,seed,t,arm)
            actual=execute_selected_current(core,journal,receipt,expected_sha256=receipt.sha256(),chosen=chosen)
            counts[chosen]+=1;selections.append(actual["selected_ids"])
            rows.append(dict(seed=seed,arm=arm,window=t,chosen=chosen,eligible=eligible,margin_measurements=values,
                            td_weights=td,preview_sha256=receipt.sha256(),predicted_selected_ids=receipt.selected_ids,
                            predicted_rng_after_sha256=data_sha256(receipt.rng_after),exact_selection=True,
                            actual=actual,priority_touched_runtime=changed,priority_rollback=True))
        if selected_baseline is None:selected_baseline=selections
        elif selections!=selected_baseline:raise RuntimeError("cross-arm actual selection differs")
        scores.extend(score(core,journal,fixtures,seed,arm,"after"))
    core.load_runtime_state(saved,remove_missing_attributes=True)
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("final owner rollback mismatch")
    return rows,scores


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[853,857,859,863,877])
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True)
    windows=[];scores=[]
    for seed in a.seeds:
        w,s=run(seed);windows.extend(w);scores.extend(s);print(seed,{arm:sum(x["current_top"] for x in s if x["arm"]==arm and x["stage"]=="after" and not x["contested"]) for arm in ARMS},flush=True)
    with (directory/"windows.jsonl").open("w") as f:
        for r in windows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    with (directory/"scores.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]),lineterminator="\n");w.writeheader();w.writerows(scores)
    summary={}
    for arm in ARMS:
        w=[x for x in windows if x["arm"]==arm];s=[x for x in scores if x["arm"]==arm and x["stage"]=="after" and not x["contested"]]
        c=[x for x in scores if x["arm"]==arm and x["stage"]=="after" and x["contested"]]
        summary[arm]=dict(windows=len(w),actual_attempts=sum(x["actual"]["attempted"] for x in w),
            preview_attempts=0,preview_discarded_writes=0,read_only_plan_evaluations=2*len(w),
            actual_writes=sum(x["actual"]["writer_calls"] for x in w),stale_writes=sum(r["writer_called"] and not r["current"] for x in w for r in x["actual"]["rows"]),
            known_queries=len(s),current_top=sum(x["current_top"] for x in s),mean_current_margin=sum(x["current_margin"] for x in s)/len(s),
            native_old_support=sum(x["native_old_support"] for x in s),native_current_support=sum(x["native_current_support"] for x in s),
            contested_abstained=sum(x["native_contested_abstention"] for x in c),
            distinct_current_owners=sum(len({x["chosen"] for x in w if x["seed"]==seed}) for seed in a.seeds),
            physical_organism_ticks=sum(x["actual"]["physical_organism_ticks"] for x in w),
            exact_selections=sum(x["exact_selection"] for x in w))
    (directory/"summary.json").write_text(json.dumps(dict(schema="lane.main_sleep_preview_v34",pin="5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f",seeds=a.seeds,arms=summary,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(summary)
if __name__=="__main__":main()
