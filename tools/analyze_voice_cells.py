"""Audit event provenance, fit isolated onset candidates, measure paired transfer."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select


def evaluate_features(sample, layout):
    import torch
    from ziwago.cognition.language.cell_binding import bind_contacts
    frames=[SimpleNamespace(**v) for v in sample["frames"]]
    fired = routed = direct = 0
    mass_total = mass_direct = 0.
    # An independent edge-by-edge reconstruction, including colliding sources.
    for f in frames:
        spikes=f.spikes_by_zone[:,0]
        edges={}
        for z,i in spikes.nonzero().tolist():
            fired+=1
            for j,w in zip(layout["targets"][z,i].tolist(),layout["weights"][z,i].tolist(),strict=True):
                if int(f.mesh_final_source[0,j])==z and w>0:
                    edges.setdefault(j,[]).append((z,i,float(spikes[z,i])*w))
        expect=(f.mesh_final_source[0]>=0).nonzero().flatten().tolist()
        require(sorted(edges)==expect, "Unexplained winner")
        check=torch.zeros_like(spikes,dtype=torch.float64)
        for j,parts in edges.items():
            total=sum(v for _,_,v in parts)
            for z,i,v in parts:
                check[z,i]+=float(f.mesh_activity[0,j])*v/total
        torch.testing.assert_close(check.float(),f.cell_source_mass)
        mass_total+=float(check.sum())
        routed+=int((check>0).sum())
        for z,(ids,values) in f.cell_contacts.items():
            selected=check[z,ids]
            direct+=int((selected>0).sum())
            mass_direct+=float(selected.sum())
    require(mass_total>0,"No actual source")
    x=sample["x"]
    result={"native":x[384:512], "zero":torch.zeros_like(x[384:512]),
            "input":x[:64],"transition":x[128:384]}
    for code in ("cell","rotate","zone"):
        result[code]=bind_contacts(frames,control=code)
    torch.testing.assert_close(result["cell"],sample["cell"],atol=0,rtol=0)
    return result,dict(fired=fired, routed=routed, direct=direct,
            mass_fraction=mass_direct/mass_total, supported=bool(direct),
            rotatable=not torch.allclose(result["cell"],result["rotate"]))


def fit(data, xs, labels, variants, directory):
    import torch
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    # Training onsets are the only rows with a new feature map. Later
    # evidence already lives in historical sufficient statistics.
    weights={}
    for arm in ("native","cell","zone","rotate","zero"):
        loop=SimpleNamespace(d_features=len(data["W"]),token_ids=data["ids"],
                             w_projector=torch.empty_like(data["W"]),last_spike_nonzero=True)
        learner=LocalProjector.resume(loop,data["statistics"])
        learner.retract(torch.stack(xs),labels)
        for x,t,v in zip(xs,labels,variants,strict=True):
            loop.last_features=x.clone()
            loop.last_features[384:512]=v[arm]
            require(learner.observe(loop,t),"Missing teacher state")
        learner.commit(loop)
        require(torch.equal(learner.counts,data["statistics"]["counts"]), "Support changed")
        if arm=="native":
            torch.testing.assert_close(loop.w_projector,data["W"],atol=1.e-6,rtol=1.e-5)
        weights[arm]=loop.w_projector
        voice.record(stage="fit",arm=arm,hash=voice.fingerprint(loop.w_projector),
                     delta=float((loop.w_projector-data["W"]).norm()))
        if arm=="cell":
            cfg=dict(data["cfg"],onset_code="cell-contacts")
            profile=dict(data,cfg=cfg,W=loop.w_projector,statistics=learner.state_dict(),
                         architecture_id=CoincidenceLanguageLoop.CELL_CONTACTS)
            with (directory/f"cell{cfg['seed']}.pt").open("xb") as file:
                torch.save(profile,file)
    return weights


def geometry(vectors, src, alt, other):
    import torch
    def normalize(x):
        return torch.nn.functional.normalize(x.double(),dim=-1)
    def cos(a,b):
        return (normalize(a)*normalize(b)).sum(1)
    cold,warm=(torch.stack([vectors[f"{arm}_{i}"] for i in range(16)]) for arm in ("cold","warm"))
    a,b,c,d=(torch.stack([vectors[k] for k in keys]) for keys in
             (src,alt,other,[k.replace("donor_","source_") for k in other]))
    own=cos(a,c)
    opposite=cos(a,b)
    # a-b and c-d point at the same requested participant across histories.
    delta=a-b
    repeat=c-d
    valid=(delta.norm(dim=1)>0)&(repeat.norm(dim=1)>0)
    score=cos(delta,repeat)
    return dict(cold_warm=float(cos(cold,warm).mean()),same_prompt=float(own.mean()),
                same_event_other_role=float(opposite.mean()),advantage=float((own-opposite).mean()),
                contrast_repeat=float(score.mean()),informative=int(valid.sum()),
                contrast_nonzero=float(score[valid].mean()) if valid.any() else None)


def measure(arm, w, code, entries, primary, alt, ids):
    import torch
    rows=[]
    for a,b in zip(primary,alt,strict=True):
        xa,xb=entries[a]["x"].clone(),entries[b]["x"].clone()
        xa[384:512]=code[a]
        xb[384:512]=code[b]
        ta,tb=entries[a]["target"],entries[b]["target"]
        i,j=ids.index(ta),ids.index(tb)
        scores,other=xa@w,xb@w
        diff=(xa-xb)*(w[:,i]-w[:,j])
        require(abs(float(diff.sum()-((scores[i]-scores[j])-(other[i]-other[j]))))<1e-5,
                "Invalid margin decomposition")
        swap=xa.clone()
        swap[384:512]=xb[384:512]
        item=dict(tag=a,target=ta,alternate_target=tb, scores=scores.tolist(),
                  alternate=other.tolist(),swap=(swap@w).tolist(),pop=float(diff[384:512].sum()),
                  total=float(diff.sum()))
        rows.append(item)
        voice.record(stage="paired",arm=arm,**item)
    return rows


def main(profile,directory):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    data=torch.load(profile,map_location="cpu",weights_only=True)
    seed=data["cfg"]["seed"]
    path=directory/f"frames{seed}"
    layout=torch.load(path/"layout.pt",map_location="cpu",weights_only=True)
    log=load(directory,f"record{seed}")
    info={r["tag"]:r for r in select(log,"onset")}
    primary=["source_"+r["key"] for r in select(log,"paired")]
    require(len(info)==96 and len(set(primary))==32,"Not a complete study")
    teacher_path=directory.parent/"voice_role_code"/f"fit_phase{seed}.log"
    teachers=[r for s in teacher_path.read_text(encoding="utf-8").splitlines()
              if s.startswith("{") and (r:=json.loads(s))["stage"]=="capture"]
    cold=[f"cold_{i}" for i in range(16)]
    require(len(teachers)==len(cold) and log[-1]["projector"]==voice.fingerprint(data["W"]),
            "Wrong teacher profile")
    entries={}
    def extract(key):
        sample=torch.load(path/f"{key}.pt",map_location="cpu",weights_only=True)
        require(voice.fingerprint(sample["x"])==info[key]["feature"], "Feature changed")
        values,stats=evaluate_features(sample,layout)
        entries[key]=dict(x=sample["x"],v=values,target=info[key]["target"])
        voice.record(stage="attribution",tag=key,**stats)
    for k,t in zip(cold,teachers,strict=True):
        require(t["prompt"]==info[k]["prompt"] and t["trace"][0]["vector"]==info[k]["feature"]
                and t["trace"][0]["observed"] and t["trace"][0]["target"]==info[k]["target"],
                "Training record does not match the row being retracted")
        extract(k)
    w=fit(data,*[[entries[k][field] for k in cold] for field in ("x","target","v")],directory)
    # Weights are finalized before evaluating any other packet.
    for key in info:
        if key not in entries:
            extract(key)
    alt=[k.replace("source_","donor_") for k in primary]
    by_prompt={info[k]["prompt"]:k for k in alt}
    other=[by_prompt[info[k]["prompt"]] for k in primary]
    require(len(by_prompt)==32 and all(info[a]["target"]==info[c]["target"]!=info[b]["target"]
             and a.split("_",1)[1]!=c.split("_",1)[1] for a,b,c in zip(primary,alt,other,strict=True)),
             "Mismatched role cohorts")
    codes={name:{k:s["v"][name] for k,s in entries.items()} for name in entries[cold[0]]["v"]}
    for name,v in codes.items():
        if name!="zero":
            voice.record(stage="geometry",arm=name,**geometry(v,primary,alt,other))
    for arm,mat in w.items():
        measure(arm,mat,codes[arm],entries,primary,alt,data["ids"])
    for ctrl in ("rotate","zero","zone"):
        measure("cell_to_"+ctrl,w["cell"],codes[ctrl],entries,primary,alt,data["ids"])
    voice.record(stage="checked",seed=seed,ids=data["ids"])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
