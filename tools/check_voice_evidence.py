"""Cross-run evidence checks for voice_state_alignment, standard library only."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from score_voice_dialogue import load, score


def main(root):
    def records(name, stage):
        return [r for r in load(root / (name+".log")) if r["stage"]==stage]

    train = {}
    raw = {}
    for p in root.glob("*.log"):
        captures = records(p.stem,"capture")
        if not captures:
            continue
        events = [entry for c in captures for entry in c["trace"]]
        raw[p.stem] = [(e["target"],e["ticks"],e["zonal"],e["winners"]) for e in events]
        fit = records(p.stem,"fit")
        supported = {e["target"] for e in events if e["observed"]}
        missing = {e["target"] for e in events} - supported
        train[p.stem] = dict(rows=len(captures), positions=len(events),
                    observed=sum(e["observed"] for e in events), missing=sorted(missing),
                    committed=bool(fit), ticks=sum(len(e["ticks"]) for e in events))
    if raw["train42"] != raw["train_population"]:
        raise ValueError("The paired ablation changed physical training evidence")
    runs = {p.stem:score(p) for p in root.glob("*.log") if records(p.stem,"score")}
    for a,b in (("free42","clock42"),("free43","clock43"),("wide42","clock_wide42")):
        if runs[a]["model"]["projector"] != runs[b]["model"]["projector"]:
            raise ValueError(f"{a}/{b} changed W")
    responses = records("phys42","response")
    if [r["ids"] for r in responses] != [r["ids"] for r in records("free42","free")]:
        raise ValueError("Probe disagrees with uninstrumented session")
    silent = []
    measurements = records("phys42","measurement")
    for r in measurements:
        calls = r["calls"]
        if ([a["tick"] for a in calls]!=[t for t in r["physical"] for _ in range(2)]
                or sum(a["actual"] for a in calls)!=r["raw_count"]):
            raise ValueError("Mismatched cortical trace")
        if r["winners"]==0:
            silent.append(dict(turn=r["turn"]+1, position=r["position"],
                    min_atp=min(a["atp"] for a in calls),
                    min_exposed_gap=min(a["best"] for a in calls if a["best"] is not None),
                    max_refractory=max(a["refractory"] for a in calls),
                    n_down=[min(a["down"] for a in calls),max(a["down"] for a in calls)],
                    spikes=r["raw_count"],ticks=len(r["physical"])))
    for seed in (42,43):
        baseline = runs[f"aligned{seed}"]
        prompts = sorted(r["prompt"] for r in baseline["rows"])
        for name in ("alternate","reverse"):
            run = runs[name+str(seed)]
            if (sorted(r["prompt"] for r in run["rows"])!=prompts
                    or baseline["model"]["projector"]!=run["model"]["projector"]):
                raise ValueError("Order comparison is not paired")
    weak = {}
    for name in runs:
        for r in records(name,"free"):
            if "gold" not in r:
                weak.setdefault(name,[]).append({k:r[k] for k in ("prompt","answer","finish","poles","resonance")})
    output = dict(physical_fit_equal=True, measurements=len(measurements), silent=silent,
                  train=train, free=runs, unscored=weak)
    (root/"summary.json").write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("silent",silent)
    for name,r in sorted(runs.items()):
        print(name,r["first"],r["exact_with_eos"],r["scored"],r["stops"],r["correct_prefix"],r["emitted"],r["ticks"])
    print("unscored",weak)


if __name__=="__main__":
    main(Path(sys.argv[1]))
