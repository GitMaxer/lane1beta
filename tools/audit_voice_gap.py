"""Independently reduce paired comparator observations, without loading Torch."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("{")]


def audit(trace, reference):
    trials = [r for r in trace if r["stage"] == "trial"]
    parent, = {tuple(r["parent"]) for r in trace if r["stage"] in ("onset", "checked")}
    final, = [r for r in trace if r["stage"] == "checked"]
    free = [r for r in reference if r["stage"] == "free"]
    loaded, = [r for r in reference if r["stage"] == "loaded"]
    if loaded["projector"] != final["W"] or loaded["frozen"] != final["frozen"]:
        raise ValueError("Changed weights or topology")
    baseline = [r for r in trials if r["arm"] in ("prefix", "0")]
    fields = ("prompt", "poles", "ids", "ticks", "spikes", "winners", "finish", "answer")
    for a, b in zip(baseline, free[:len(baseline)], strict=True):
        if any(a[k] != b[k] for k in fields):
            raise ValueError("Instrumentation changed the natural trajectory")
    known = [r for r, b in zip(baseline, free) if b.get("gold")]
    def spatial(group):
        scores = [x for trial in group for x in trial["observations"] if x["event"]]
        for trial in group:
            ids = [x["winner"] for x in trial["observations"] if x["event"]]
            if ids != trial["ids"]:
                raise ValueError("SLL scores do not explain selected IDs")
        return dict(decisions=len(scores), changes=sum(v["winner"] != v["rotated"] for v in scores),
                    median_logit_l2=median(v["shift"] for v in scores))
    ends = {}
    for trial in trials:
        if trial["arm"] == "prefix":
            continue
        token = trial["observations"][-1]
        cells = token["columns"]
        if len(set(r["tick"] for r in cells)) != token["ticks"]:
            raise ValueError("Unexpected tick support")
        ends[trial["arm"]] = dict(answer=trial["answer"], finish=trial["finish"],
            emitted=len(trial["ids"]), decoding_ticks=sum(trial["ticks"]),
            last_ticks=token["ticks"], final_window_counts={key: sum(c[key] for c in cells)
                for key in ("above","blocked","metabolic","spikes","wake_inputs","post_latch_above")},
            mean_column_energy=mean(c["energy"] for c in cells),
            mean_down_cells_per_column=mean(c["down"] for c in cells))
    return dict(parent=parent, matched_prompts=len(baseline), spatial_known=spatial(known),
                spatial_including_interventions=spatial(trials), interventions=ends)


def audit_latches(trace):
    alive = {}
    rolls = [r for r in trace if r["stage"] == "latches"]
    trials = [r for r in trace if r["stage"] == "trial"]
    root = []
    arms = {}
    for roll, trial in zip(rolls, trials, strict=True):
        prefix = roll["arm"] == "prefix"
        branch = alive if prefix else dict(alive)
        if roll["arm"] != trial["arm"]:
            raise ValueError("Unpaired trial")
        for r in roll["transitions"]:
            for idx in r["left"]:
                branch.pop((r["column"], idx))
            for reason in ("energy_entry", "inhibitory_entry"):
                for idx in r[reason]:
                    cell = r["column"], idx
                    if cell in branch:
                        raise ValueError("Repeated entry")
                    branch[cell] = (r["tick"], reason)
            if sum(c == r["column"] for c, _ in branch) != r["active"]:
                raise ValueError("Latch inventory mismatch")
        if prefix:
            root.extend(roll["transitions"])
            continue
        columns = trial["observations"][-1]["columns"]
        window = {v["tick"] for v in columns}
        steps = [v for v in roll["transitions"] if v["tick"] in window]
        if not steps or len(steps) != len(columns):
            raise ValueError("No matching pool transitions")
        arms[roll["arm"]] = dict(
            final_tick=max(window), terminal_latches=len(branch),
            from_energy=sum(reason=="energy_entry" for _, reason in branch.values()),
            from_inhibition=sum(reason=="inhibitory_entry" for _, reason in branch.values()),
            entered_before_final_window=sum(tick < min(window) for tick,_ in branch.values()),
            oldest_entry_tick=min((v[0] for v in branch.values()), default=None),
            max_wake_input=max(r["strength_max"] for r in steps),
            min_wake_threshold=min(r["wake_threshold"] for r in steps),
            min_energy=min(r["energy_min"] for r in steps),
            max_exit_energy=max(r["exit_energy"] for r in steps),
            ready_but_weak_cell_ticks=sum(r["ready_but_weak"] for r in steps),
            down_cell_ticks=sum(r["active"] for r in steps),
            wake_exits=sum(len(r["left"]) for r in steps))
    return dict(pre_branch_entries={k:sum(len(r[k]) for r in root)
                for k in ("energy_entry","inhibitory_entry","left")}, parent_latches=len(alive), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--track-latches", action="store_true")
    args = parser.parse_args()
    folder = args.directory
    trace = rows(folder/("latches.log" if args.track_latches else "comparator.log"))
    result = audit(trace, rows(folder/"context.log"))
    if args.track_latches:
        result["latches"] = audit_latches(trace)
    name = "latch_summary.json" if args.track_latches else "gap_summary.json"
    with (folder/name).open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
