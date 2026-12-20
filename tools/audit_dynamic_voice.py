"""Audit fixed records and estimate static FF geometry. Never run a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def read(d,stem,stage):
    lines=(d/(stem+".log")).read_text(encoding="utf-8").splitlines()
    records=[json.loads(l) for l in lines if l.startswith("{")]
    if not records or records[-1]["stage"]!="checked":
        raise ValueError(f"Incomplete run {stem}")
    return [r for r in records if r["stage"]==stage]


def check(value,why):
    if not value:
        raise ValueError(why)


def language(d,n):
    trials=read(d,"bind"+n,"binding")
    arms=("off","aligned","swapped")
    by={(r["condition"],r["index"],r["arm"]):r for r in trials}
    check(len(by)==len(trials)==88,"Missing or duplicate generation")
    totals={}
    for arm in arms:
        totals[arm]={}
        for c in ("inverse","inverse_new","inverse_short","direct"):
            if c=="direct" and arm=="swapped":
                continue
            group=[by[c,i,arm] for i in range(8)]
            counts=Counter()
            for r in group:
                old=by[c,r["index"],"off"]
                check((r["prompt"],r["expected"],r["trace"]["original"])==
                      (old["prompt"],old["expected"],old["trace"]["original"]),"Unpaired inputs")
                if r["index"]==0:
                    check(r["trace"]["pole"]==old["trace"]["pole"],"Initial native pole changed")
                ok=r["answer"]==r["expected"] and r["finish"]=="learned_eos"
                check(r["exact"]==ok,"Exact-ID discrepancy")
                counts["full"]+=int(ok)
                counts["first"]+=int(r["first"])
                counts["sensory_match"]+=int(r["aligned"])
                counts["eos"]+=int(r["finish"]=="learned_eos")
                counts["off_event"]+=int(bool(r["answer"]) and r["answer"].rstrip(".")
                                         not in r["prompt"].split(".")[0].split())
                counts["wins"]+=int(ok and not old["exact"])
                counts["losses"]+=int(not ok and old["exact"])
                counts["changed"]+=int(old["ids"]!=r["ids"])
                if c=="direct":
                    check(all(r[k]==old[k] for k in ("ids","spikes","ticks","poles","trace")),
                          "Direct utterance regressed")
            totals[arm][c]=dict(counts)
    return totals


def populations(d,n):
    h=read(d,"pop"+n+"_r1","population")
    check(len(h)==32,"Missing population data")
    indexed={(r["index"],r["arm"]):r for r in h}
    check(len(indexed)==len(h),"Duplicate population data")
    base={i:r for (i,a),r in indexed.items() if a=="base"}
    check(len(base)==8,"Missing base")
    summary={}
    for a in ["base","poisson","ou","window"]:
        rows=[indexed[j,a] for j in base]
        cells=[c for r in rows for g in r["cells"] for c in g]
        changes=Counter()
        for r in rows:
            ref=base[r["index"]]["first"]
            for k in ("query","ff_first","fired","raster","features"):
                changes[k]+=int(r["first"]["hashes"][k]!=ref["hashes"][k])
            if a in ("poisson","ou"):
                check(r["counts"]["changed"]>0,"No effective intervention")
        summary[a]=dict(distinct={k:len({r["first"]["hashes"][k] for r in rows})
                                 for k in ("ff_first","fired","raster","features")},
                        changes=dict(changes),spikes=len(cells),
                        ff_ranks=dict(Counter(c["ff_rank"] for c in cells)),
                        ticks=[len(r["first"]["ticks"]) for r in rows])
    moves=read(d,"route"+n,"redirect")
    check(len(moves)==8 and {r["index"] for r in moves}==set(base),"Missing redirection")
    summary["redirect"]=dict(full=sum(r["actual"]==r["predicted"] for r in moves),
        overlap=sum(len([x for x in r["actual"] if x in r["predicted"]]) for r in moves),
        expected=sum(len(r["predicted"]) for r in moves),
        moved=sum(r["actual"]!=r["old"] for r in moves),
        changed_winner=sum(r["first"]["controls"]["self"]["winner"]!=
                    base[r["index"]]["first"]["controls"]["self"]["winner"] for r in moves))
    return summary


def history(d,n):
    records=read(d,"onset"+n,"onset")
    check(len(records)==24,"Missing onset data")
    summary={}
    baseline={r["index"]:r for r in records if r["arm"]=="stream"}
    for a in ["stream","reversed","independent"]:
        rows=[r for r in records if r["arm"]==a]
        check(sorted(r["index"] for r in rows)==list(range(8)),"Missing onset")
        summary[a]=dict(full=sum(r["exact"] for r in rows),
               first_counts=[len(r["onset"]["fired"]) for r in rows],
               union=len({tuple(t) for r in rows for t in r["onset"]["fired"]}),
               supports=len({str(r["onset"]["fired"]) for r in rows}),
               changed=sum(r["ids"]!=baseline[r["index"]]["ids"] for r in rows),
               distinct_features=len({r["onset"]["features"] for r in rows}))
    return summary


def controls(d,n):
    baseline={r["index"]:r for r in read(d,"pop"+n+"_r1","population") if r["arm"]=="base"}
    records=read(d,"common"+n,"component")
    reference=read(d,"reference"+n,"onset")
    bound={r["index"]:r for r in read(d,"onset"+n,"onset") if r["arm"]=="independent"}
    check(len(records)==len(reference)==16,"Missing controls")
    output={}
    for arm in ("common","residual"):
        rr=[r for r in records if r["arm"]==arm]
        check({r["index"] for r in rr}==set(baseline),"Missing common-mode observation")
        for r in rr:
            check(not r["zeros"] and r["min_delta"]>0,"Degenerate drive")
            for k in ("ff_first","query","pole"):
                check(r["first"]["hashes"][k]==baseline[r["index"]]["first"]["hashes"][k],
                      "Unpaired control")
        output[arm]=dict(supports=len({str(r["cells"]) for r in rr if r["cells"]}),
            coverage=sum(bool(r["cells"]) for r in rr),
            max_norm_error=max(r["max_norm_error"] for r in rr),
            changed=sum(r["first"]["controls"].get("self",{}).get("winner")!=
                baseline[r["index"]]["first"]["controls"]["self"]["winner"] for r in rr),
            top1=sum(r["first"]["controls"].get("self",{}).get("winner")==r["first"]["target"]
                     for r in rr))
    for arm in ("inverse_phase","direct_phase"):
        rr=[r for r in reference if r["arm"]==arm]
        check({r["index"] for r in rr}==set(bound),"Missing phase control")
        if arm=="inverse_phase":
            check(all(r["prompt"]==bound[r["index"]]["prompt"] and
                      r["poles"]==bound[r["index"]]["poles"] for r in rr),"Unpaired inverse")
        else:
            check({r["prompt"] for r in rr}=={r["prompt"] for r in baseline.values()},
                  "Unpaired direct")
        output[arm]=dict(supports=len({str(r["onset"]["fired"]) for r in rr}),
                         full=sum(r["exact"] for r in rr),
                         union=len({tuple(t) for r in rr for t in r["onset"]["fired"]}))
    return output


def projection(d,archive):
    """Static factorial decomposition. No claims about simulated spiking."""
    corpus=json.loads(Path(__file__).with_name("voice_role_crossed.json").read_text())
    train=np.array([i for i,r in enumerate(corpus) if r["split"]=="train"])
    test=np.array([i for i,r in enumerate(corpus) if r["split"]=="heldout"])
    result={}
    for s,tag in [("42","cross"),("43","replica")]:
        items=[]
        for i in range(len(corpus)):
            with np.load(archive/(tag+"_frames")/f"{i:03d}.npz") as f:
                items.append(f["ff_first"][:,0,:])
        x=np.stack(items).astype(float)
        for t in ["42","43"]:
            with np.load(d/("route"+t)/"layout.npz") as f:
                w=f["w"].astype(float)
                gain=f["gains"].astype(float)
                xx=np.where(abs(x)>float(f["threshold"]),x,0)
            mean=xx[train].mean(0)
            norm=np.linalg.norm(w,axis=-1,keepdims=True)
            normalized=w/np.where(norm==0,1,norm)
            score={}
            for name,v,mat,k in [("initial",xx,w,gain),("equal_row_norm",xx,normalized,gain),
                                 ("equal_layer_gain",xx,w,1),("remove_train_mean",xx-mean,w,gain)]:
                z=(np.einsum("pzi,zji->pzj",v[test],mat).clip(min=0)*k).reshape(len(test),-1)
                check((z.max(1)>0).all(),"Silent static projection")
                score[name]=dict(Counter(f"{i//w.shape[1]}:{i%w.shape[1]}" for i in z.argmax(1)))
            dot=np.einsum("zi,zji->zj",mean,w)
            denom=np.linalg.norm(mean,axis=-1)[:,None]*norm[:,:,0]
            cos=dot/np.where(denom==0,1,denom)
            a,b=np.unravel_index((dot*gain).argmax(),dot.shape)
            result[f"input{s}_matrix{t}"]=dict(maxima=score,common_winner=[int(a),int(b)],
                row_norm_rank=int(1+(norm[a]>norm[a,b]).sum()),
                cosine_rank=int(1+(cos[a]>cos[a,b]).sum()),cosine=float(cos[a,b]),
                train_common_fraction=float((mean**2).sum()/np.square(xx[train]).sum((1,2)).mean()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--controls",action="store_true")
    args=p.parse_args()
    d=args.directory
    report={f.__name__:{n:f(d,n) for n in ("42","43")} for f in (language,populations,history)}
    report["static_projection"]=projection(d,args.archive)
    if args.controls:
        report["controls"]={n:controls(d,n) for n in ("42","43")}
    with (d/("results.json" if args.controls else "summary.json")).open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2,allow_nan=False)
    print("checked", sorted(report))
