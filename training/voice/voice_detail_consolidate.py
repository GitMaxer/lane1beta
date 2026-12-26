"""Cross-fit read timing and marginalize onset variability without new model runs."""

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
from voice_detail_fit import timing,prepare
from rescore_population_credit import require


def matrices(rows,ids,gate):
    import torch
    from ziwago.cognition.language.partner_trace import design
    x=torch.stack([r["x"][:,:516] for r in rows])
    g=(design(x).float()@gate).clamp(0,1)
    g[:,0].zero_()
    u=torch.stack([r["memory"] for r in rows])
    y=torch.tensor([[ids.index(t) for t in r["gold"]] for r in rows])
    return x,g,u,y


def features(x,g,u):
    import torch
    return torch.cat((x,(g[...,None]*u[:,None]).flatten(2)),dim=-1)


def fit_once(base,ids,rows,policy):
    import torch
    from ziwago.cognition.language.detail_consolidation import moments
    from ziwago.cognition.language.local_projector import LocalProjector
    old=base["statistics"]
    gate=timing(rows,old["ridge"])
    x,g,u,y=matrices(rows,ids,gate)
    labels=torch.nn.functional.one_hot(y,len(ids)).double()
    loop=SimpleNamespace(w_projector=torch.zeros(708,len(ids)),d_features=708,token_ids=ids)
    local=LocalProjector.resume(loop,dict(old,gram=torch.nn.functional.pad(old["gram"],(0,192,0,192)),
                                          cross=torch.nn.functional.pad(old["cross"],(0,0,0,192))))
    if policy=="joint":
        v=features(x,g,u).flatten(0,1).double()
        gram,cross=v.T@v,v.T@labels.flatten(0,1)
    elif policy=="marginal":
        gram,cross=moments(x,g,u,y[:,[2,3,6]],labels)
    else:
        raise ValueError(policy)
    local.gram+=gram
    local.cross+=cross
    local.counts+=labels.sum((0,1)).long()
    local.commit(loop)
    return gate,loop.w_projector,local.state_dict()


def edge(r):
    return tuple(sorted([r["gold"][0],r["gold"][5]]))


def evaluate(base,ids,rows,policy):
    import torch
    correct=[]
    for excluded in sorted(set(map(edge,rows))):
        training=[r for r in rows if edge(r)!=excluded]
        validation=[r for r in rows if edge(r)==excluded]
        gate,w,_=fit_once(base,ids,training,policy)
        x,g,u,y=matrices(validation,ids,gate)
        correct.append((features(x,g,u)@w).argmax(-1)==y)
    correct=torch.cat(correct)
    return dict(correct=correct.sum(0).tolist(),n=len(correct),tokens=int(correct.sum()),
                complete=int(correct.all(1).sum()))


def run(d,n):
    import torch
    from voice_selective_fit import read
    data,base,ledger,rows=prepare(d,n)
    for policy in ("joint","marginal"):
        cv=evaluate(base,data["ids"],rows,policy)
        gate,w,stats=fit_once(base,data["ids"],rows,policy)
        x,g,u,y=matrices(rows,data["ids"],gate)
        correct=(features(x,g,u)@w).argmax(-1)==y
        voice.record(stage="edge_cv",seed=n,policy=policy,held_edge=cv,train=correct.sum(0).tolist(),
                     projector=voice.fingerprint(w),weight_norm=float(w.norm()),
                     tail_norm=float(w[516:].norm()))
        if policy=="joint":
            torch.testing.assert_close(w,read(d,"detail",n)["W"],atol=1e-5,rtol=1e-5)
        else:
            profile=dict(base,cfg=data["cfg"],architecture_id=data["architecture_id"],
                         detail_basis=data["basis"],detail_gate=gate,W=w,statistics=stats,
                         ids=data["ids"],experience=ledger.state_dict(),detail_fit=policy)
            with (d/f"{policy}{n}.pt").open("xb") as f:
                torch.save(profile,f)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        run(Path(sys.argv[1]),n)
