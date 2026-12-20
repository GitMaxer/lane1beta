"""Cross-state cell identities before any decoder or population compression."""
from pathlib import Path
from statistics import mean
import sys
import json
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select


def sender_sets(packet):
    import torch
    import torch.nn.functional as F
    fired=set()
    admitted=set()
    contacts={}
    contributors=shared=positive=0
    active_features=[]
    for f in packet["frames"]:
        mass=f["cell_source_mass"]
        active=(mass.sum(1)>0).nonzero().flatten()
        if len(active)>1:
            contributors+=1
            dirs=F.normalize(f["zone_afferents"][active,0],dim=1)
            shared+=int(torch.allclose(dirs,dirs[0].expand_as(dirs)))
        for z,i in mass.nonzero().tolist():
            fired.add((z,i))
        for z,(ids,values) in f["cell_contacts"].items():
            for i,v in zip(ids.tolist(),values,strict=True):
                if not mass[z,i]>0:
                    continue
                admitted.add((z,i))
                positive+=1
                active_features.append(int(v.count_nonzero()))
                contacts[z,i]=contacts.get((z,i),0)+v*mass[z,i]
    require(bool(fired), "No final source cell")
    return dict(routed=fired,positive=admitted,contacts=contacts,multi=contributors,
                shared=shared,nnz=active_features,count=positive)


def comparison(a,b):
    import torch.nn.functional as F
    result={}
    for k in ("routed","positive"):
        overlap=a[k]&b[k]
        union=a[k]|b[k]
        result[k]=dict(intersection=len(overlap),union=len(union),
                       overlap=len(overlap)/len(union) if union else None,
                       both=bool(a[k] and b[k]))
    shared=a["positive"]&b["positive"]
    result["shared_contact_cos"]=[float(F.cosine_similarity(
        a["contacts"][key],b["contacts"][key],dim=0)) for key in sorted(shared)]
    return result


def summarize(rows):
    results={}
    for k in ("routed","positive"):
        matches=[r[k] for r in rows]
        valid=[v for v in matches if v["both"]]
        results[k]=dict(n=len(rows),both=len(valid),any_shared=sum(v["intersection"]>0 for v in valid),
                        mean_jaccard=mean(v["overlap"] for v in valid) if valid else None)
    contact=[v for r in rows for v in r["shared_contact_cos"]]
    results["common_contact_count"]=len(contact)
    results["common_contact_cos"]=mean(contact) if contact else None
    return results


def main(folder):
    voice.verify_limiter()
    import torch
    torch.set_num_threads(1)
    output={}
    all_rows={}
    for n in (42,43):
        log=load(folder,f"record{n}")
        rows={r["tag"]:r for r in select(log,"onset")}
        path=folder/f"frames{n}"
        info={}
        for tag,r in rows.items():
            packet=torch.load(path/f"{tag}.pt",map_location="cpu",weights_only=True)
            require(voice.fingerprint(packet["x"])==r["feature"], "Feature drift")
            info[tag]=sender_sets(packet)
        sources=["source_"+r["key"] for r in select(log,"paired")]
        lookup={r["prompt"]:k for k,r in rows.items() if k.startswith("donor_")}
        require(len(lookup)==len(sources)==32,"Missing forks")
        checks={"train_repeat":[(f"cold_{i}",f"warm_{i}") for i in range(16)],
                "same_prompt":[(k,lookup[rows[k]["prompt"]]) for k in sources],
                "different_role":[(k,k.replace("source_","donor_")) for k in sources]}
        groups={}
        for group,keys in checks.items():
            result=[]
            for a,b in keys:
                require((rows[a]["prompt"]==rows[b]["prompt"])==(group!="different_role"),
                        "Mismatch in identity contrast")
                compared=comparison(info[a],info[b])
                voice.record(stage="overlap",seed=n,group=group,left=a,right=b,**compared)
                result.append(compared)
            groups[group]=summarize(result)
            all_rows.setdefault(group,[]).extend(result)
        held=[v for k,v in info.items() if k.startswith(("donor_","source_"))]
        groups["held"]=dict(multizone_ticks=sum(v["multi"] for v in held),
                    shared_direction=sum(v["shared"] for v in held),
                    active_inputs=mean(c for v in held for c in v["nnz"]),
                    individual_cells=sum(v["count"] for v in held),
                    prompts_with_one=sum(len(v["positive"])==1 for v in held))
        output[str(n)]=groups
    output["combined"]={k:summarize(v) for k,v in all_rows.items()}
    with (folder/"senders.json").open("x", encoding="utf-8") as file:
        json.dump(output,file,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=[42,43])


if __name__=="__main__":
    main(Path(sys.argv[1]))
