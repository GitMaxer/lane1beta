"""Cross-check literal questions, frozen W and full free answers across three wordings."""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from align_voice_questions import alternative
from rescore_voice_voltage import load,require,select,free_summary


def audit(d,n,*,include_shared=False,include_separate=False):
    fit=load(d,f"calibrate{n}")
    train=select(fit,"pair")
    missing=select(fit,"missing")
    require(len(train+missing)==16 and {r["key"] for r in train+missing}=={f"cold_{i}" for i in range(16)},
            "Unaccounted training events")
    taught={r["variant"] for r in train+missing}
    require(all(alternative(r["text"])==r["variant"] for r in train+missing),"Incorrect wordings")
    original=load(d,f"free_joint{n}")
    locked,=select(original,"spec")
    require(locked["projector"]==fit[-1]["projector"],"Decoder drift")
    ids=locked["ids"]
    canonical=select(original,"free")
    result={"calibration":select(fit,"fit"), "observed":len(train),"missing":missing}
    rows={}
    def compare(log,ref,arm):
        spec,=select(log,"spec")
        require(spec["ids"]==ids and spec["seed"]==n and spec["arm"]==arm,"Incompatible comparison")
        if arm!="original":
            require(spec["projector"]==locked["projector"],"Different W")
        data=select(log,"free")
        require(len(data)==len(ref),"Missing output")
        for a,b in zip(data,ref,strict=True):
            require(a["prompt"]==b["prompt"] and a["condition"]==b["condition"] and
                    a["index"]==b["index"] and a["prompt"] not in taught,"Wrong held-out item")
            if a["index"]==0:
                require(a["raster"]==b["raster"],"Upstream event mismatch")
        return data
    rephrased=[dict(r,prompt=alternative(r["prompt"])) for r in canonical[-24:]]
    reference=select(load(d,f"rephrase_joint{n}"),"free")
    for a,b in zip(rephrased,reference,strict=True):
        require((a["prompt"],a["expected"],a["target"])==(b["prompt"],b["expected"],b["target"]),
                "Mismatch after question replacement")
    arms=("original","joint","aligned","mispaired")
    if include_shared:
        fit_shared,=select(load(d,f"stability{n}"),"checked")
        require(fit_shared["projector"]==locked["projector"] and fit_shared["rank"]==2
                and fit_shared["pairs"]==len(train) and fit_shared["missing"]==len(missing)
                and fit_shared["anchors"]==[f"{h}_{i}" for h in ("cold","warm") for i in range(16)],
                "Unverified training anchors or decoder")
        result["shared_calibration"]=fit_shared
        arms+=("shared",)
    if include_separate:
        cv=load(d,"crossfit")
        require(include_shared and cv[-1]["eligible"], "Crossfit rejected")
        profile,=select(cv,"profile",seed=n)
        require(profile["projector"]==locked["projector"] and profile["rank"]==2,
                "Different decoder or rank")
        cvrow,=select(cv,"crossfit",seed=n)
        for arm,worst in cvrow["worst"].items():
            obs=select(cv,"out_of_fold",seed=n,arm=arm)
            require(len(obs)==len({tuple(row["excluded"]) for row in obs})==4,"Bad crossfit groups")
            for kind in ("variant","cold","warm"):
                errors=[x for r in obs for x in r["errors"][kind]]
                require(len(errors)==(len(train) if kind=="variant" else 16)
                        and abs(sum(errors)/len(errors)-cvrow["means"][arm][kind])<1e-12,
                        "Out-of-fold discrepancy")
            require(max(cvrow["means"][arm].values())==worst,"Wrong worst error")
        require(cvrow["worst"]["separate"]<min(cvrow["worst"][k] for k in ("shared","identity","aligned")),
                "Candidate did not qualify")
        result["crossfit"]=cvrow
        arms+=("separate",)
    for arm in arms:
        current=compare(load(d,f"rephrase_{arm}{n}"),reference,arm)
        rows[arm]=current
        s=free_summary(current,reference,ids)
        s.update(both=sum(a["exact"] and b["exact"] for a,b in zip(current[::2],current[1::2],strict=True)),
                 handed=sum(a["exact"] for a in current if "Who handed over " in a["prompt"]),
                 got=sum(a["exact"] for a in current if "Who got " in a["prompt"]))
        result[arm]=s
    protected=compare(load(d,f"free_aligned{n}"),canonical,"aligned")
    result["retention"]={"prior":free_summary(protected[:32],canonical[:32],ids),
                         "fresh":free_summary(protected[32:],canonical[32:],ids)}
    result["joint_success"]=sum(a["exact"] and b["exact"] for a,b in zip(canonical[32:],reference,strict=True))
    result["aligned_success"]=sum(a["exact"] and b["exact"] for a,b in zip(protected[32:],rows["aligned"],strict=True))
    if include_shared:
        held=compare(load(d,f"free_shared{n}"),canonical,"shared")
        result["shared_retention"]={"prior":free_summary(held[:32],canonical[:32],ids),
                                    "fresh":free_summary(held[32:],canonical[32:],ids)}
        result["shared_success"]=sum(a["exact"] and b["exact"]
                                      for a,b in zip(held[32:],rows["shared"],strict=True))
        trajectories={"joint":canonical[32:],"aligned":protected[32:],"shared":held[32:]}
        if include_separate:
            trial=compare(load(d,f"free_separate{n}"),canonical,"separate")
            result["separate_retention"]={"prior":free_summary(trial[:32],canonical[:32],ids),
                                          "fresh":free_summary(trial[32:],canonical[32:],ids)}
            result["separate_success"]=sum(a["exact"] and b["exact"]
                                            for a,b in zip(trial[32:],rows["separate"],strict=True))
            trajectories["separate"]=trial[32:]
        for arm,base in trajectories.items():
            a,b=base,rows[arm]
            result[arm]["all_four"]=sum(all(v["exact"] for v in a[i:i+2]+b[i:i+2])
                                         for i in range(0,24,2))
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    if sys.argv[2:] not in ([],["--shared"],["--separate"]):
        raise SystemExit("Expected folder [--shared | --separate]")
    shared=bool(sys.argv[2:])
    separate=sys.argv[2:]==["--separate"]
    results={n:audit(d,n,include_shared=shared,include_separate=separate) for n in (42,43)}
    name="separate.json" if separate else ("stability.json" if shared else "alignment.json")
    with (d/name).open("x",encoding="utf-8") as file:
        json.dump(results,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(results))))
