"""Independent stdlib check of the feature exchange from component logits."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select


def rescore(folder):
    stream = select(load(folder, "exchange"), "exchange")
    require(len(stream) == 64, "Incomplete exchange")
    take = {
        "original": (), "population": ("population",), "direction": ("population",),
        "afferent_history": ("current", "history"), "transition": ("transition",),
        "sensory": ("current", "history", "transition"), "rate": ("rate",),
        "all": ("current", "history", "transition", "population", "rate"),
    }
    for seed in (42, 43):
        obs = {r["prompt"]: r for r in select(load(folder, f"live{seed}_r1"), "onset", arm="base")}
        records = [r for r in stream if r["seed"] == seed]
        mapping = {r["receiver"]: r["donor"] for r in records}
        require(len(obs) == len(records) == len(mapping) == 32 and mapping.keys() == obs.keys(),
                "Wrong coverage")
        for r in records:
            require(mapping[r["donor"]] == r["receiver"], "Missing reverse direction")
            left, right = obs[r["receiver"]], obs[r["donor"]]
            require(left["prompt"].split(". ")[0] == right["prompt"].split(". ")[0]
                    and left["condition"] == right["condition"] and left["target"] != right["target"],
                    "Not an event-matched contrast")
            require(r["ticks"] == [left["onset_ticks"], right["onset_ticks"]]
                    and r["vocabulary"] == left["address"]["ids"] == right["address"]["ids"]
                    and [r["source_id"], r["donor_id"]] == [left["ids"][0], right["ids"][0]]
                    and [r["source_target"], r["donor_target"]] == [left["target"], right["target"]],
                    "Pair metadata mismatch")
            a, b = left["address"]["blocks"], right["address"]["blocks"]
            require(r["variants"].keys() == take.keys(), "Missing intervention")
            for name, keys in take.items():
                arm = r["variants"][name]
                ratio = a["population"]["norm"] / b["population"]["norm"] if name == "direction" else 1
                scores = [sum(b[k]["logits"][j] * ratio if k in keys else a[k]["logits"][j]
                              for k in a) for j in range(len(r["vocabulary"]))]
                require(all(abs(p-q) < 1e-5 for p, q in zip(scores, arm["scores"], strict=True))
                        and r["vocabulary"][scores.index(max(scores))] == arm["winner"],
                        "Counterfactual mismatch")

    summary = {}
    for key in ("42", "43", "combined"):
        rows = [r for r in stream if key == "combined" or str(r["seed"]) == key]
        diff = [r for r in rows if r["source_id"] != r["donor_id"]]
        correct = [r for r in diff if r["source_id"] == r["source_target"]
                   and r["donor_id"] == r["donor_target"]]
        groups = dict(distinct=diff, both_correct=correct,
                      both_correct_one_tick=[r for r in correct if r["ticks"] == [1, 1]])
        summary[key] = dict(n=len(rows), sizes={k: len(v) for k,v in groups.items()},
                            variants={name: dict(
                                changed=sum(r["variants"][name]["winner"] != r["source_id"] for r in rows),
                                donor={k: sum(r["variants"][name]["winner"] == r["donor_id"] for r in v)
                                       for k,v in groups.items()}) for name in take})
    return summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    summary = rescore(folder)
    with (folder / "exchange.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    print(json.dumps({"stage": "checked", "directions": summary["combined"]["n"]}))
