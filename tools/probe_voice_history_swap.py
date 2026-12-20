"""Cross the history and requested role at fixed non-intervened SLL features and W."""
from pathlib import Path
import json
import sys
from statistics import mean
from types import SimpleNamespace


def history_pairs(rows):
    """Align the reciprocal questions by exact text and verify both fork starts."""
    by_tag = {}
    sides = {"source": {}, "donor": {}}
    for r in rows:
        try:
            tag, prompt = r["tag"], r["prompt"]
            side, _, key = tag.partition("_")
            if (not key or side not in sides or tag in by_tag or not prompt
                    or prompt in sides[side] or not r["parent"]
                    or type(r["target"]) is not int):
                raise ValueError("Invalid or ambiguous observation")
        except (KeyError, AttributeError, TypeError) as e:
            raise ValueError("Incomplete history record") from e
        by_tag[tag] = r
        sides[side][prompt] = tag
    if not by_tag or sides["source"].keys() != sides["donor"].keys():
        raise ValueError("Expected matched prompts on both sides")
    aligned = []
    for prompt, a in sides["source"].items():
        b = "donor_" + a.split("_", 1)[1]
        c = sides["donor"][prompt]
        if (b not in by_tag or by_tag[a]["parent"] != by_tag[b]["parent"]
                or by_tag[a]["parent"] == by_tag[c]["parent"]
                or by_tag[a]["target"] == by_tag[b]["target"]
                or by_tag[a]["target"] != by_tag[c]["target"]):
            raise ValueError("Bad parent or target in role/history comparison")
        aligned.append((a, b, c))
    return aligned


def main(folder):
    sys.path.insert(0, str(Path(__file__).parent.resolve()))
    import mesh_voice as voice
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    from ziwago.cognition.language.cell_binding import bind_contacts
    from rescore_population_credit import load, require, select
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    result = {}
    for n in (42,43):
        records = load(folder, f"record{n}")
        parents = {r["key"]: r["parent"] for r in select(records,"paired")}
        rows = [dict(r, parent=parents[r["tag"].split("_",1)[1]])
                for r in select(records,"onset") if r["tag"].startswith(("source_","donor_"))]
        groups = history_pairs(rows)
        require(len(groups)==len(parents)==32, "Incomplete held-out archive")
        reference = load(folder,f"analysis{n}")
        ids = reference[-1]["ids"]
        frames = {}
        for r in rows:
            tag = r["tag"]
            packet = torch.load(folder/f"frames{n}"/(tag+".pt"), map_location="cpu", weights_only=True)
            x = packet["x"]
            require(voice.fingerprint(x)==r["feature"], "Feature drift")
            ticks = [SimpleNamespace(**v) for v in packet["frames"]]
            frames[tag] = {"native":x, "cell":x.clone(), "zone":x.clone()}
            for code in ("cell","zone"):
                frames[tag][code][384:512] = bind_contacts(ticks,control=code)
        profiles = {"native":folder.parent/"voice_dynamic_binding"/f"bound{n}.pt",
                    "cell":folder/f"cell{n}.pt", "zone":folder/f"carrier{n}.pt"}
        result[n] = {}
        for arm, path in profiles.items():
            data = torch.load(path, map_location="cpu", weights_only=True)
            w = data["W"]
            fit, = select(reference,"fit",arm=arm)
            require(data["ids"]==ids and voice.fingerprint(w)==fit["hash"], "Unexpected W")
            saved = {r["tag"]:r for r in select(reference,"paired",arm=arm)}
            require(len(saved)==32, "Missing baseline decisions")
            result[n][arm] = {}
            for block, window in (("population",slice(384,512)),("transition",slice(128,384))):
                observations = []
                for a,b,c in groups:
                    row = saved[a]
                    x = frames[a][arm]
                    base = x @ w
                    require(base.tolist()==row["scores"], "First decision drift")
                    first = ids[int(base.argmax())]
                    t,u = row["target"],row["alternate_target"]
                    i,j = ids.index(t),ids.index(u)
                    answers = {}
                    for factor, donor in (("role",b),("history",c)):
                        alternate = x.clone()
                        alternate[window] = frames[donor][arm][window]
                        logits = alternate @ w
                        if block=="population" and factor=="role":
                            require(logits.tolist()==row["swap"],"Role intervention drift")
                        delta = (base[i]-base[j])-(logits[i]-logits[j])
                        answers[factor] = dict(choice=ids[int(logits.argmax())], gap=float(delta),
                                              scores=logits.tolist())
                    item = dict(main=a,other_role=b,other_state=c,first=first,target=t,opposite=u,
                                scores=base.tolist(),**answers)
                    voice.record(stage="swap",seed=n,arm=arm,block=block,**item)
                    observations.append(item)
                summary = {}
                for factor in ("role","history"):
                    summary[factor] = dict(
                        n=len(observations),
                        changed=sum(o[factor]["choice"]!=o["first"] for o in observations),
                        to_other=sum(o[factor]["choice"]==o["opposite"]!=o["first"] for o in observations),
                        harmed=sum(o[factor]["choice"]!=o["first"]==o["target"] for o in observations),
                        recovered=sum(o["first"]!=o[factor]["choice"]==o["target"] for o in observations),
                        mean_gap=mean(o[factor]["gap"] for o in observations),
                        mean_abs_gap=mean(abs(o[factor]["gap"]) for o in observations))
                result[n][arm][block] = summary
    with (folder/"history_swap.json").open("x", encoding="utf-8") as file:
        json.dump(result,file,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=list(result),ids=ids)


if __name__=="__main__":
    main(Path(sys.argv[1]))
