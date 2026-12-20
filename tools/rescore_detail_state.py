"""Join neural observations to reference decisions and paired intervention rollouts."""
from pathlib import Path
import sys
import json
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load,require,select
from rescore_voice_details import language


def summarize(d,n,stem):
    ref=load(d,f"direct{n}")
    spec=select(ref,"spec")[0]
    pairs=select(ref,"free")
    phys_log = f"complete_phys{n}" if (d / f"complete_phys{n}.log").exists() else f"phys{n}"
    phys_records=load(d,phys_log)
    require(len(select(phys_records,"checked"))==1,"Incomplete physiology log")
    physiological=select(phys_records,"physiology")
    signatures={(r["group"],r["index"],j):s for r in pairs for j,s in enumerate(r["detail"])}
    seen=set()
    for m in physiological:
        key=m["group"],m["index"],m["position"]
        s=signatures[key]
        require(key not in seen and m["active"]==s["active"] and m["ticks"]==len(s["ticks"])
                and m["start"]==s["ticks"][0],"Unmatched observations")
        require(m["supra"]==m["met_only"]+m["ref_only"]+m["both"]+m["emitted"],
                "Comparator partition mismatch")
        seen.add(key)
    require(seen==set(signatures),"Missing observation")
    failed=[m for m in physiological if not m["active"]]
    cells=[c for m in failed for c in m["cells_by_tick"]]
    require(len(failed)==sum(r["finish"]=="no_mesh_event" for r in pairs),"Stop count mismatch")
    state=dict(decisions=len(seen),failed=len(failed),
               sums={k:sum(r[k] for r in failed) for k in (
                   "cells","down","ready_weak","drained","free","wake","supra",
                   "ref_only","met_only","both","emitted")},
               max_input=max(c["input_max"] for c in cells),
               min_mean_atp=min(c["atp"] for c in cells),
               wake_threshold=sorted({c["cue_threshold"] for c in cells}),
               exit_atp=sorted({c["exit_atp"] for c in cells}),
               windows_with_supra=sum(m["supra"]>0 for m in failed),
               failed_after_correct_prefix=sum(r["finish"]=="no_mesh_event" and
                   r["gold"][:len(r["ids"])]==r["ids"] for r in pairs))
    experiment=load(d,f"{stem}{n}")
    new=select(experiment,"free")
    require(select(experiment,"spec")[0]["W"]==spec["W"],"Different projector")
    pieces={s.strip():i for s,i in zip(spec["vocabulary"],spec["ids"],strict=True)}
    scores=language(d,n,stem,pieces)
    interventions=[e for r in new for e in r["redistribution"]]
    require(all(v["final_window"] and v["moved"]>0 for v in interventions),"Out-of-window update")
    require(all(len(r["ticks"])==len(r["detail"]) and max(r["ticks"])<=28
                and all(s["active"] or i==len(r["detail"])-1 for i,s in enumerate(r["detail"]))
                for r in new),"Unexpected timing")
    outcome=Counter()
    for old,current in zip(pairs,new,strict=True):
        require((old["prompt"],old["gold"])==(current["prompt"],current["gold"]),"Different question")
        def category(r):
            return "exact" if r["exact"] else "silent" if r["finish"]=="no_mesh_event" else "other"
        outcome[category(old)+"_to_"+category(current)]+=1
    return dict(physiology=state,language=scores,changes=dict(outcome),
                previous_ticks=sum(sum(r["ticks"]) for r in pairs),
                new_ticks=sum(sum(r["ticks"]) for r in new),
                touched_turns=sum(bool(r["redistribution"]) for r in new),
                column_ticks=len(interventions),
                total_spikes=sum(sum(r["spikes"]) for r in new),
                reference_spikes=sum(sum(r["spikes"]) for r in pairs),
                peak_column_spikes=max((e["spikes"] for e in interventions),default=0),
                peak_column_wakes=max((e["wakes"] for e in interventions),default=0),
                intervention_spikes=sum(e["spikes"] for e in interventions),
                wakes=sum(e["wakes"] for e in interventions),
                max_layer_error=max(x["max_layer_error"] for x in new))


if __name__=="__main__":
    d=Path(sys.argv[1])
    stem=sys.argv[2]
    data={str(n):summarize(d,n,stem) for n in (42,43)}
    with (d/f"{stem}_results.json").open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False,ensure_ascii=False)
