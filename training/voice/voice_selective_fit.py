"""Fit and persist a selective update from independently verified events."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_selective_data import references
from rescore_population_credit import load,require,select


def read(d,key,n):
    import torch
    return torch.load(d/f"{key}{n}.pt",map_location="cpu",weights_only=True)


def fit(d,n):
    import torch
    from ziwago.cognition.language.local_projector import LocalProjector
    old=d.parent/"voice_active_experience"
    parent,source=read(old,"repair",n),read(old,"links",n)
    logged=load(d,f"anchors{n}")
    grow=load(old,f"grow{n}")
    require(select(logged,"spec")[0]["source"]==voice.fingerprint(parent["W"])
            ==select(grow,"extend")[0]["source"] and
            select(grow,"commit",arm="links")[0]["projector"]==voice.fingerprint(source["W"])
            and parent["cfg"]==source["cfg"] and parent["frozen"]==source["frozen"],"Profile drift")
    bank=read(d,"events_anchors",n)
    accepted=[]
    for ep,rec,(uid,names,views) in zip(bank,select(logged,"observed"),references(),strict=True):
        require(uid==ep["uid"]==rec["uid"] and ep["views"]==views
                and ep["targets"]==rec["targets"] and ep["flags"]==rec["flags"]
                and rec["hash"]==ep["hash"]==voice.fingerprint(ep["x"]),"Reference drift")
        if all(ep["flags"]) and all(ep["observed"]):
            accepted.append(ep)
    x=torch.cat([e["x"] for e in accepted])
    labels=[t for e in accepted for row in e["targets"] for t in row]
    ids=parent["ids"]
    require([ids[int((v@parent["W"]).argmax())] for v in x]==
            [t for e in accepted for t in e["predictions"]],"Inconsistent prior decision")
    loop=SimpleNamespace(w_projector=source["W"].clone(),d_features=len(source["W"]),
                         token_ids=source["ids"])
    learner=LocalProjector.resume(loop,source["statistics"])
    learner.commit(loop)
    require(torch.equal(loop.w_projector,source["W"]),"Baseline mismatch")
    learner.retain(parent["W"],ids,x,labels)
    learner.commit(loop)
    result=dict(source,W=loop.w_projector.clone(),statistics=learner.state_dict())
    with (d/f"selective{n}.pt").open("xb") as f:
        torch.save(result,f)
    disk=read(d,"selective",n)
    replay=LocalProjector.resume(loop,disk["statistics"])
    replay.commit(loop)
    require(torch.equal(disk["W"],loop.w_projector) and
            all(torch.equal(source["statistics"][k],disk["statistics"][k])
                for k in ("gram","counts","cross")),"Projection or history mismatch")
    voice.record(stage="commit",seed=n,source=voice.fingerprint(source["W"]),
                 projector=voice.fingerprint(result["W"]),accepted=[e["uid"] for e in accepted],
                 ignored=[e["uid"] for e in bank if not all(e["observed"])],
                 reference=voice.fingerprint(x),prior=voice.fingerprint(parent["W"]),
                 unconstrained_step=float((source["W"][:,:len(ids)]-parent["W"]).norm()),
                 **learner.last_retention)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        fit(Path(sys.argv[1]),n)
    voice.record(stage="checked",seeds=[42,43])
