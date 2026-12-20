"""Independent stdlib audit of reversal tests, free speech, and replay coverage."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
import argparse
import sys

sys.path.insert(0,str(Path(__file__).parent.resolve()))
from check_voice_role_transfer import blocks, new_blocks


def require(ok, label):
    if not ok:
        raise ValueError(label)


def records(folder,name):
    text=(folder/f"{name}.log").read_text(encoding="utf-8")
    rows=[json.loads(line) for line in text.splitlines() if line.startswith("{")]
    require(rows[-1]["stage"]=="checked",name+": missing checked record")
    return rows


def by(rows,key):
    result=defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def free_metrics(rows):
    exact=sum(r["answer"]==r["expected"] and r["finish"]=="learned_eos" for r in rows)
    require(exact==sum(r["exact"] for r in rows),"surface / ID discrepancy")
    # This fixture uses single names as answers. Inspect outputs only after
    # generation. Count malformed strings and wrong participants separately.
    names={r["expected"] for r in rows}
    absent=sum(r["answer"] in names and r["answer"].rstrip(".") not in
               r["prompt"].split(". ")[0].split() for r in rows)
    return dict(n=len(rows), exact=exact, finish=dict(Counter(r["finish"] for r in rows)),
                answer_histogram=dict(Counter(r["answer"] for r in rows)),
                absent_participant=absent,
                ticks=sum(sum(r["ticks"]) for r in rows),
                errors=[dict(prompt=r["prompt"],expected=r["expected"],answer=r["answer"],
                             finish=r["finish"]) for r in rows if not r["exact"]])


def audit_fork(folder,name):
    rows=by(records(folder,name),"stage")
    spec,=rows["spec"]
    checked,=rows["checked"]
    fit,=rows["fit"]
    require(fit["projector"]==checked["projector"] and fit["frozen"]==checked["frozen"],"weight drift")
    source=json.loads(Path(__file__).with_name(spec["data"]).read_text(encoding="utf-8"))
    require([r["prompt"] for r in source if r["split"]=="train"]==[r["prompt"] for r in rows["capture"]],"fit split")
    require(len(rows["free"])==len(source)==spec["all_rows"],"missing decisions")
    for x,r in zip(source,rows["free"],strict=True):
        require((x["prompt"],x["answer"],x["split"],x["pair"])==
                (r["prompt"],r["expected"],r["split"],r["pair"]),"misaligned fixture")
        require(r["ids"][0]==r["first"]["controls"]["self"]["winner"],"first-step mismatch")
        if r["exact"]:
            require(r["ids"][0]==r["first"]["target"],"first-step target mismatch")
    result=dict(config=spec["cfg"], frozen=checked["frozen"], W=checked["projector"],ids=checked["ids"])
    for split,g in by(rows["free"],"split").items():
        result[split]=dict(**free_metrics(g),
            first=sum(r["first"]["target"]==r["ids"][0] for r in g),
            address_flip=sum(r["first"]["controls"]["addresses"]["winner"]!=r["ids"][0] for r in g),
            time_flip=sum(r["first"]["controls"]["time"]["winner"]!=r["ids"][0] for r in g))
    ceilings={}
    for key in ["sdr","pole","query","ff_first","fired","won","source","raster","u"]:
        buckets=defaultdict(Counter)
        for r in rows["free"]:
            buckets[r["first"]["hashes"][key]][r["expected"]]+=1
        # Diagnostic ceiling for a deterministic function of this single tensor.
        # Labels count collisions *after* the run. No model is fit here.
        ceilings[key]=dict(unique=len(buckets),maximum_correct=sum(max(c.values()) for c in buckets.values()))
    result["collisions"]=ceilings
    result["reversed_pairs_equal"]={k:sum(r["l2"][k]==0 for r in rows["distance"])
                                     for k in rows["distance"][0]["l2"]}
    return result


def audit_replay(folder,name,original):
    rows=by(records(folder,"audit_"+name),"stage")
    require(rows["fit"][0]["W"]==original["W"] and rows["fit"][0]["max_dW"]==0,"native replay W")
    result={}
    for code,g in by(rows["replay"],"code").items():
        require(len(g)==rows["checked"][0]["n"]==24,"replay count")
        metrics=[r["metrics"] for r in g if r["split"]=="heldout"]
        require(len(metrics)==8,"held-out denominator")
        result[code]={}
        for key in ("self","without","address_roll","swap_support","swap_delay"):
            paired=[r for r in metrics if key in r]
            entry=dict(n=len(paired))
            if paired:
                entry.update(correct=sum(r[key]["correct"] for r in paired),
                             nll=mean(r[key]["nll"] for r in paired),
                             paired_dNLL=mean(r[key]["nll"]-r["self"]["nll"] for r in paired),
                             flips=sum(r[key]["winner"]!=r["self"]["winner"] for r in paired))
            result[code][key]=entry
    require(result["native"]["self"]["correct"]==original["heldout"]["first"],"native replay choices")
    return result


def audit_transfer(folder,name,expected):
    rows=by(records(folder,name),"stage")
    loaded,=rows["loaded"]
    checked,=rows["checked"]
    require(loaded["projector"]==checked["projector"],"continuous W drift")
    result={}
    for k,g in by(rows["transfer"],"condition").items():
        cases=expected["dialogue" if k=="native-query" else k]
        require([(r["prompt"],r["expected"]) for r in g]==cases,"changes across blocks")
        result[k]=dict(**free_metrics(g),first=sum(r["first"] for r in g))
    require(expected.keys()<=result.keys(),"incomplete blocks")
    return dict(W=checked["projector"],seed=loaded["cfg"]["seed"],blocks=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    base=json.loads(Path(__file__).with_name("voice_role_crossed.json").read_text(encoding="utf-8"))
    expected=blocks(base)
    original={n:audit_fork(args.folder,n) for n in ("native","consistent","cross","replica")}
    replay={n:audit_replay(args.folder,n,original[n]) for n in ("cross","replica")}
    transfer={n:audit_transfer(args.folder,n,expected) for n in
              ("transfer_cross","transfer_replica","repeat_cross","repeat_replica",
               "test_phase42","test_phase43")}
    for n in ("cross","replica"):
        require(transfer["transfer_"+n]["W"]==original[n]["W"],"wrong profile")
    extra={n:audit_transfer(args.folder,"novel_"+n,new_blocks(base))
           for n in ("cross","phase42","replica","phase43")}
    for n,r in extra.items():
        src=("test_" if n.startswith("phase") else "transfer_")+n
        require(r["W"]==transfer[src]["W"],"weights changed before additional transfer")
    for n,r in {**transfer,**extra}.items():
        print(n,{k:v["exact"] for k,v in r["blocks"].items()})
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(dict(generation=original,onset_replay=replay,continuous=transfer,novel=extra),file,
                  indent=2,ensure_ascii=False,allow_nan=False)


if __name__=="__main__":
    main()
