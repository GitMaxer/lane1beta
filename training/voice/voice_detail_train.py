"""Direct update: verify sensory isolation, match fields and teach the one W."""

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
from voice_detail_fit import paired
from voice_detail_capture import capture
from voice_detail_consolidate import fit_once,edge
from voice_detail_align import match
from voice_selective_fit import read
from rescore_population_credit import require


def consolidate(d,n,data,base):
    import torch
    data,base,ledger,rows=paired(data,base,n)
    order,scores=match(rows)
    edges=set(map(edge,rows))
    for group in edges:
        cv_order,_=match([r for r in rows if edge(r)!=group])
        require(torch.equal(order,cv_order),"Unstable field order")
    basis=dict(data["basis"],sites=data["basis"]["sites"][order])
    current=[dict(r,memory=r["memory"][[0]+[1+j for j in order.tolist()]]) for r in rows]
    gate,w,stats=fit_once(base,data["ids"],current,"joint")
    profile=dict(base,cfg=data["cfg"],architecture_id=data["architecture_id"],detail_basis=basis,
                 detail_gate=gate,W=w,statistics=stats,ids=data["ids"],experience=ledger.state_dict(),
                 detail_fit="direct",detail_pooling="sum")
    require((stats["counts"]>0).all() and int(stats["counts"].sum())==
            int(base["statistics"]["counts"].sum())+sum(len(r["gold"]) for r in rows),
            "Support mismatch")
    with (d/f"direct{n}.pt").open("xb") as f:
        torch.save(profile,f)
    saved=read(d,"direct",n)
    require(torch.equal(w,saved["W"]) and profile["experience"]==saved["experience"],"Save drift")
    voice.record(stage="checked",seed=n,contrasts=scores.tolist(),order=order.tolist(),folds=len(edges),
                 sites=basis["sites"].tolist(),support=stats["counts"].tolist(),W=voice.fingerprint(w))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    d,n=Path(sys.argv[1]),int(sys.argv[2])
    consolidate(d,n,*capture(d,n,direct=True))
