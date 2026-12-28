"""V32 same native SWR window, exactly one current write per window.

Each arm previews a real current-seeded sleep window on its disposable
owner, restores complete state, and re-executes native selection with a
single admitted current episode. Previews actually run writer(s) and
are explicitly charged, not free native lookahead. No default runtime.
"""
from __future__ import annotations
import argparse,csv,json,math,random
from collections import Counter
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .sleep_panel_v31 import fixture,score
from .versioned_sleep import run_native_sleep_window

ARMS=("random0","random1","td","deficit","balanced")

@torch.no_grad()
def priority(core,journal,ids,counts,seed,window,arm):
    if not ids:raise ValueError("no actual current selection")
    h=core.life.hippo;ro=core.dendritic_plateau_readout
    snapshot=core.export_runtime_state();before=data_sha256(snapshot)
    by={ep[5]["dht_episode_id"]:ep for ep in h.episodic.episodes}
    values={}
    try:
      for eid in ids:
        payload=by[eid][5]
        if len(payload["target_ids"])!=1:raise ValueError("single-token apical fixture required")
        token=payload["target_ids"][0];col=ro.tok_to_col[token]
        q=payload["query"].detach().float().flatten()
        logits=ro.apical_logits(ro.apical_episode_code(q))
        if not torch.isfinite(logits).all():raise RuntimeError("nonfinite native apical logits")
        other=logits.clone();other[col]=-torch.inf
        margin=float(logits[col]-other.max())
        values[eid]=dict(margin=margin,target=token,observed_writes=counts[eid])
    finally:
       # The native sparse-logits implementation can mutate readout cache/
       # telemetry. Never let a diagnostic margin change the replay owner.
       mutated=data_sha256(core.export_runtime_state())!=before
       core.load_runtime_state(snapshot,remove_missing_attributes=True)
       if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("priority measurement rollback failed")
    if arm.startswith("random"):
        sel=random.Random(seed*1009+window*7+int(arm[-1])).choice(ids)
    elif arm=="deficit":
        sel=min(ids,key=lambda i:(values[i]["margin"],i))
    elif arm=="balanced":
        sel=min(ids,key=lambda i:(counts[i],values[i]["margin"],i))
    elif arm=="td":
        # Explicit bound episode payload TD/error comes from actual
        # replay callback receipt, set below in caller (not answer).
        raise ValueError("TD requires actual preview callback values")
    else:raise ValueError("unknown priority arm")
    return sel,values,mutated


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
            snapshot=core.export_runtime_state();anchor=data_sha256(snapshot)
            preview=run_native_sleep_window(core,journal,valid_at=1,known_at=2,policy="current_seeded")
            eligible=[r["native_episode_id"] for r in preview["rows"] if r["current"]]
            td={r["native_episode_id"]:abs(r["td_weight"]) for r in preview["rows"] if r["current"]}
            core.load_runtime_state(snapshot,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("preview rollback mismatch")
            if not eligible:raise RuntimeError("current priority seed failed to produce current resident")
            if arm=="td":
                chosen=max(eligible,key=lambda i:(td[i],-i))
                _,values,changed=priority(core,journal,eligible,counts,seed,t,"random0")
            else:chosen,values,changed=priority(core,journal,eligible,counts,seed,t,arm)
            actual=run_native_sleep_window(core,journal,valid_at=1,known_at=2,policy="matched_seeded",allow_ids=(chosen,))
            if (actual["selected_ids"]!=preview["selected_ids"] or actual["writer_calls"]!=1
                    or actual["stats"]["apical_replay_updates"]!=1
                    or any(r["writer_called"] and (not r["current"] or r["native_episode_id"]!=chosen) for r in actual["rows"])):
                raise RuntimeError("one-write native budget or window changed")
            counts[chosen]+=1;selections.append(actual["selected_ids"])
            rows.append(dict(seed=seed,arm=arm,window=t,chosen=chosen,eligible=eligible,margin_measurements=values,
                             td_weights=td,preview=preview,actual=actual,preview_rollback=True,priority_touched_runtime=changed,priority_rollback=True))
        if selected_baseline is None:selected_baseline=selections
        elif selections!=selected_baseline:raise RuntimeError("cross-arm native SWR windows differ")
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
            preview_attempts=sum(x["preview"]["attempted"] for x in w),preview_discarded_writes=sum(x["preview"]["writer_calls"] for x in w),
            actual_writes=sum(x["actual"]["writer_calls"] for x in w),stale_writes=sum(r["writer_called"] and not r["current"] for x in w for r in x["actual"]["rows"]),
            known_queries=len(s),current_top=sum(x["current_top"] for x in s),mean_current_margin=sum(x["current_margin"] for x in s)/len(s),
            native_old_support=sum(x["native_old_support"] for x in s),native_current_support=sum(x["native_current_support"] for x in s),
            contested_abstained=sum(x["native_contested_abstention"] for x in c),
            distinct_current_owners=sum(len({x["chosen"] for x in w if x["seed"]==seed}) for seed in a.seeds),
            physical_organism_ticks=sum(x["actual"]["physical_organism_ticks"]+x["preview"]["physical_organism_ticks"] for x in w))
    (directory/"summary.json").write_text(json.dumps(dict(schema="lane.main_sleep_priority_v32",pin="5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f",seeds=a.seeds,arms=summary,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(summary)
if __name__=="__main__":main()
