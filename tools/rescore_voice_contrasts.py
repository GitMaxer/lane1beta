"""End-to-end contrast check. All paired questions are scored after training."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_voice_partner import audit_partner
from rescore_voice_vocabulary import compare
from rescore_voice_active import audit,decisions,verify_rows
from voice_vocabulary import PEOPLE8,test_new as new_cases
from voice_curriculum import evaluation
from rescore_population_credit import load,require,select


def run(d,n):
    import torch
    audit_partner(d,n)
    def saved(stem):
        return torch.load(d/f"{stem}{n}.pt",map_location="cpu",weights_only=True)
    spec,=select(load(d,"contrasts"),"commit",seed=n)
    ref=saved("repair")
    full=saved("links")
    p=saved("protected")
    ids=p["ids"]
    k=len(ref["ids"])
    w=p["W"]
    require(ids[:k]==ref["ids"] and ids==full["ids"] and
            torch.equal(w[:,k:],full["W"][:,k:]) and p["experience"]==full["experience"] and
            "statistics" not in p and voice.fingerprint(w)==spec["projector"],"Incorrect constrained fit")
    shift=w[:,:k].double()-ref["W"].double()
    torch.testing.assert_close(shift,shift.mean(1,keepdim=True).expand_as(shift),atol=1.e-6,rtol=0.)
    torch.testing.assert_close(w[:,:k].double().mean(1),full["W"][:,:k].double().mean(1),
                               atol=1.e-6,rtol=0.)
    initial=load(d,f"plus_repair{n}")
    extension=load(d,f"vocab_links{n}")
    review=load(d,f"vocab_protected{n}")
    meta,=select(review,"spec")
    source,=select(extension,"spec")
    require(meta["projector"]==spec["projector"] and meta["arm"]=="protected" and
            review[-1]["parent"]==meta["parent"] and
            all(meta[f]==source[f] for f in ("cfg","seed","parent","beam","branch","ids","mode",
                                             "ngrams","coverage","max_tokens")),"Unmatched protocol")
    rows=select(review,"free")
    baseline=select(extension,"free")
    prior=select(initial,"free")
    traces=saved("trajectory_vocab_protected")
    total=0
    for row,other,x in zip(rows,baseline,traces,strict=True):
        if row["index"]==0:
            require(row["detail"][0]["raster"]==other["detail"][0]["raster"],"Unmatched first event")
        require(voice.fingerprint(x)==row["x_hash"],"Different trajectory")
        for f,step in zip(x,row["detail"],strict=True):
            if step["active"]:
                torch.testing.assert_close(f@w,torch.tensor(step["scores"]))
                total+=1
    old=[(g,j,prompt,a) for g,items in evaluation() for j,(prompt,a) in enumerate(items)]
    new=[(g,j,prompt,a) for g,items in new_cases() for j,(prompt,a) in enumerate(items)]
    tokens=audit(d,n)["tokens"]
    tokens.update(zip(PEOPLE8[-2:],ids[-2:],strict=True))
    result=verify_rows(rows,old+new,ids,tokens)
    result["new"]=decisions(rows[len(old):])
    result["retention"]=compare(prior[:len(old)],rows[:len(old)])
    result["active_replayed"]=total
    result["restored_losses"]=[]
    for a,b,c in zip(prior[:len(old)],baseline[:len(old)],rows[:len(old)],strict=True):
        if a["exact"] and not b["exact"] and c["exact"]:
            result["restored_losses"].append(a["prompt"])
    return result


if __name__=="__main__":
    voice.verify_limiter()
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    d=Path(sys.argv[1])
    summary={n:{"protected":run(d,n)} for n in (42,43)}
    a=torch.load(d/"request42_json"/"learned42.pt",map_location="cpu",weights_only=True)
    b=torch.load(d/"exchange42.pt",map_location="cpu",weights_only=True)
    # External UIDs index the full offer. The experiment numbered only
    # requested pairs. Prove a one-to-one mapping from actual lesson records.
    external=select(load(d,"request42_json"),"observed")
    control=select(load(d,"partner_teach42"),"observed")
    source=json.loads((d/"teacher.json").read_text(encoding="utf-8"))
    offered={item["uid"]:item for row in source["offers"]["exchange"] for item in row["lessons"]}
    mapping={}
    for event in external:
        uid=event["uid"]
        require(event["views"]==offered[uid]["views"],"External lesson content changed")
        match,=[r for r in control if r["views"]==event["views"]]
        require(dict(event,uid=match["uid"])==match,"External lesson features differ")
        mapping[uid]=match["uid"]
    require(len(mapping)==len(set(mapping.values()))==len(external)==4,"Non-bijective lesson mapping")
    mapped=dict(a["experience"],receipts=[(mapping.get(k,k),*receipt)
                for k,*receipt in a["experience"]["receipts"]])
    require(mapped==b["experience"] and torch.equal(a["W"],b["W"]) and
            all(torch.equal(a["statistics"][k],b["statistics"][k]) for k in ("gram","counts","cross")),
            "External lesson import did not reproduce reference")
    payload=json.dumps(summary,indent=2,allow_nan=False)
    with (d/"protection.json").open("x",encoding="utf-8") as file:
        file.write(payload)
    voice.record(stage="checked",seeds=[42,43],verified_external_import=True,uid_mapping=mapping)
