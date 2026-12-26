"""Laboratory comparison: use stable old contrasts as the projection center.

No evaluator or held-out traces are read. Only verified prior references
and actual matched teaching events constrain this fit.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_population_credit import load,require,select


def fit(d,n,extended):
    import torch
    from ziwago.cognition.language.local_projector import preserve_contrasts
    from ziwago.cognition.language.selective_projector import references,project
    old=d.parent/"voice_active_experience"
    prior=read(old,"repair",n)
    source=read(d,"plain",n) if extended else read(old,"links",n)
    selective=read(d,"selective",n)
    previous=selective["statistics"]["retention"]
    parent,=select(load(d,"project"),"commit",seed=n)
    require(source["ids"][:len(prior["ids"])]==prior["ids"]
            and parent["prior"]==voice.fingerprint(prior["W"])
            and parent["projector"]==voice.fingerprint(selective["W"])
            and prior["frozen"]==source["frozen"] and prior["cfg"]==source["cfg"],"Parent mismatch")
    events=read(old,"events_links",n)
    if extended:
        growth=load(d,f"grow{n}")
        accepted=set(select(growth,"support")[0]["accepted"])
        events+= [ep for ep in read(d,"events_growth",n) if ep["uid"] in accepted]
        require(len(events)==8+len(accepted),"Lost a matched episode")
    for item in events:
        require(all(item["flags"]) and all(item["observed"]) and
                voice.fingerprint(item["x"])==item["hash"],"Unverified or incomplete lesson")
    x=torch.cat([e["x"] for e in events])
    y=torch.tensor([source["ids"].index(t) for e in events for row in e["targets"] for t in row])
    # A formerly wrong answer never becomes a label. All winners here are
    # checked against the supplied, independent teacher.
    fresh=references(source["W"],x,y)
    combined=dict(version=1,observed=previous["observed"]+fresh["observed"],
                  columns=len(source["ids"]))
    for field in ("x","y","floor"):
        combined[field]=torch.cat([previous[field],fresh[field]])
    center=preserve_contrasts(prior["W"],source["W"])
    result,details=project(center,combined)
    def wrong(w):
        return int(((x@w).argmax(1)!=y).sum())
    details.update(new_support=len(y),unconstrained_errors=wrong(source["W"]),
                   center_errors=wrong(center),result_errors=wrong(result),
                   free_distance=float((result-source["W"]).norm()),
                   center_distance=float((center-source["W"]).norm()))
    # Deliberately inference-only. There is no second matrix in this profile.
    p={k:v for k,v in source.items() if k!="statistics"}
    p.update(W=result,constraint="joint_verified_projection_v1")
    return p,details


def main(d,arm):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    require(arm in ("elastic","elastic19"),"Unexpected comparison")
    for n in (42,43):
        p,stats=fit(d,n,arm=="elastic19")
        with (d/f"{arm}{n}.pt").open("xb") as file:
            torch.save(p,file)
        require(torch.equal(read(d,arm,n)["W"],p["W"]),"Roundtrip")
        voice.record(stage="commit",seed=n,arm=arm,ids=p["ids"],projector=voice.fingerprint(p["W"]),**stats)
    voice.record(stage="checked",arm=arm)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
