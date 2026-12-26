"""Adapt only synapses from a training-identified memory field, in one W."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_detail_growth import evaluate
from voice_selective_fit import read
from rescore_population_credit import require


def adapt(d,n):
    import torch
    from ziwago.cognition.language.detail_consolidation import choose_detail_field
    from ziwago.cognition.language.local_projector import LocalProjector
    base=read(d,"direct",n)
    grown=read(d,"grown",n)
    ids=grown["ids"]
    old=base["ids"]
    require(ids[:len(old)]==old and len(ids)>len(old),"Expected a vocabulary extension")
    new=set(ids)-set(old)
    episodes=read(d,"events_extension",n)
    features=[]
    labels=[]
    seen=set()
    for ep in episodes:
        require(voice.fingerprint(ep["x"])==ep["hash"] and ep["uid"] not in seen,
                "Invalid teaching receipt")
        seen.add(ep["uid"])
        if not all(ep["observed"]):
            continue
        targets=sum(ep["targets"],[])
        idx=[i for i,t in enumerate(targets) if t in new]
        require(len(idx)==2 and idx[0]<len(ep["targets"][0])<=idx[1]
                and targets[idx[0]]==targets[idx[1]] and all(ep["flags"]),"Unpaired lexical contrast")
        features.append(ep["x"][idx,516:].reshape(2,3,64).mean(0))
        labels.append(targets[idx[0]])
    x,y=torch.stack(features),torch.tensor(labels)
    require(set(labels)==new,"Missing lexical evidence")
    chosen,scores=choose_detail_field(x,y)
    for i in range(len(x)):
        keep=torch.arange(len(x))!=i
        require(choose_detail_field(x[keep],y[keep])[0]==chosen,"Unstable lexical channel")
    prior=torch.nn.functional.pad(base["W"],(0,len(new)))
    shadow=SimpleNamespace(w_projector=prior.clone(),d_features=len(prior),token_ids=ids)
    local=LocalProjector.resume(shadow,grown["statistics"])
    local.commit(shadow)
    require(torch.equal(grown["W"],shadow.w_projector),"Unmatched complete update")
    mask=torch.zeros(len(prior),dtype=torch.bool)
    mask[516+64*chosen:516+64*(chosen+1)]=True
    local.restrict_rows(prior,mask)
    local.commit(shadow)
    w=shadow.w_projector
    require(torch.equal(prior[~mask],w[~mask]) and not torch.equal(prior,w),"Wrong eligible rows")
    adapted=dict(grown,W=w.clone(),statistics=local.state_dict())
    with (d/f"selective{n}.pt").open("xb") as f:
        torch.save(adapted,f)
    voice.record(stage="channel",seed=n,contrasts=scores.tolist(),selected=chosen,
                 folds=len(y),eligible=int(mask.sum()),frozen=int((~mask).sum()),
                 global_shift=float((grown["W"][~mask]-prior[~mask]).norm()),
                 selective_shift=float((w[~mask]-prior[~mask]).norm()),W=voice.fingerprint(w))
    return read(d,"selective",n)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    d,n=Path(sys.argv[1]),int(sys.argv[2])
    np.random.seed(n)
    data=adapt(d,n)
    core=voice.build(data["cfg"])
    evaluate(core,data,"selective")
    voice.record(stage="checked",seed=n,arm="selective")
