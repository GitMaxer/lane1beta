"""One local W update from continuous TRAIN onsets. No second decoder."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from bind_voice_roles import trials
from probe_voice_credit import instrument
from probe_voice_delivery import parent_id


def fit_block(w,stats,x,targets,sl):
    """Solve the constrained centered ridge objective on old + new evidence.

    Optimize rows sl of W, conditioning on the fixed complement. A new
    observation is applied once, using the original projector regularizer.
    """
    import torch
    ids=stats["ids"]
    if (w.ndim!=2 or len(ids)!=w.shape[1] or len(set(ids))!=len(ids)
            or x.shape!=(len(targets),w.shape[0]) or not len(x)
            or not isinstance(sl,slice) or sl.step not in (1,None) or not len(w[sl])
            or stats["gram"].shape!=(len(w),len(w)) or stats["cross"].shape!=w.shape
            or not math.isfinite(stats["ridge"]) or stats["ridge"]<=0
            or any(t not in ids for t in targets)
            or any(not v.is_floating_point() or not v.isfinite().all()
                   for v in (w,x,stats["gram"],stats["cross"]))):
        raise ValueError("Invalid local update")
    with torch.no_grad():
        x=x.double()
        cols=torch.tensor([ids.index(t) for t in targets],device=x.device)
        cross=stats["cross"].double().index_add(1,cols,x.T)
        gram=stats["gram"].double()+x.T@x
        gram.diagonal().add_(stats["ridge"])
        fixed=w.double().clone()
        fixed[sl]=0
        residual=(cross-cross.mean(1,keepdim=True))[sl]-gram[sl]@fixed
        result=w.clone()
        result[sl]=torch.cholesky_solve(residual,torch.linalg.cholesky(gram[sl,sl])).to(w)
        if not result.isfinite().all():
            raise ValueError("Invalid local solution")
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("live",type=Path)
    parser.add_argument("save",type=Path)
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_grad_enabled(False)
    data=torch.load(args.profile,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    rows=voice.read((Path(__file__).resolve().parents[2] / "tools" / "voice_role_crossed.json"))
    train=[r for r in rows if r["split"]=="train"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    parent=parent_id(core)
    loop=core.spiking_language_loop
    old=data["W"]
    sl=slice(384,512)
    targets,xs,rotated=[],[],[]
    learner=LocalProjector.resume(loop,data["statistics"])
    for start in range(0,len(train),8):
        with core.evaluation_context():
            for j,row in enumerate(train[start:start+8],start):
                evidence=[]
                with instrument(core,None,evidence):
                    free=voice.generate(core,row["prompt"],cfg,8,continuous=True)
                (diag,x,m,_),=evidence
                target=core.encode_text(row["answer"])[0]
                voice.record(stage="observation",index=j,target=target,**diag,**free)
                if not diag["coverage"]:
                    continue
                xs.append(x)
                targets.append(target)
                y=x.clone()
                y[sl]=m.roll(1)@loop.mesh_vector_encoder@loop.temporal_encoder
                rotated.append(y)
                # Same training cases and evidence for the full LocalProjector.
                from types import SimpleNamespace
                learner.observe(SimpleNamespace(token_ids=loop.token_ids,last_spike_nonzero=True,
                                                last_features=x),target)
        if parent_id(core)!=parent:
            raise RuntimeError("Training escaped the parent")
    x=torch.stack(xs)
    pop=fit_block(old,data["statistics"],x,targets,sl)
    if not torch.equal(pop[:384],old[:384]) or not torch.equal(pop[512:],old[512:]):
        raise RuntimeError("Conditional update escaped population rows")
    full=fit_block(old,data["statistics"],x,targets,slice(None))
    learner.commit(loop)
    torch.testing.assert_close(loop.w_projector,full,atol=1.e-6,rtol=1.e-5)
    shuffled=fit_block(old,data["statistics"],torch.stack(rotated),targets,sl)
    options={"frozen":old,"population":pop,"address_control":shuffled,"all_rows":full}
    with args.save.open("xb") as f:
        torch.save(dict(train=x,targets=targets,control=torch.stack(rotated),
                        weights=options,ids=data["ids"],cfg=cfg),f)
    for name,w in options.items():
        voice.record(stage="fit",arm=name,n=len(x),delta=float((w-old).norm()),
                     pop_delta=float((w-old)[sl].norm()),W=voice.fingerprint(w))
    # No held-out observation is loaded before all candidate matrices are frozen.
    history=[json.loads(line) for line in args.live.with_suffix(".log").read_text(
             encoding="utf-8").splitlines() if line.startswith("{")]
    if (history[-1]["stage"]!="checked" or history[-1]["projector"]!=voice.fingerprint(old)
            or history[-1]["parent"]!=parent):
        raise ValueError("Wrong baseline")
    records=[r for r in history if r["stage"]=="onset" and r["arm"]=="base"]
    for row in records:
        with np.load(args.live/("base_%s_%s.npz"%(row["condition"],row["index"]))) as f:
            value=torch.from_numpy(f["x"])
        torch.testing.assert_close(value@old,torch.tensor(row["address"]["scores"]))
        idx=data["ids"].index(row["target"])
        for arm,w in options.items():
            scores=value@w
            voice.record(stage="paired",arm=arm,condition=row["condition"],index=row["index"],
                        correct=int(scores.argmax())==idx,nll=float(-scores.log_softmax(0)[idx]),
                        scores=scores.tolist())
    for arm,w in options.items():
        if arm=="frozen":
            continue
        loop.w_projector.copy_(w)
        for condition,(pairs,_) in trials(rows).items():
            with core.evaluation_context():
                for j,(prompt,answer) in enumerate(pairs):
                    evidence=[]
                    with instrument(core,None,evidence):
                        free=voice.generate(core,prompt,cfg,8,continuous=True)
                    (diag,_,_,_),=evidence
                    gold=core.encode_text(answer)+[core.eos_token_id]
                    voice.record(stage="generation",arm=arm,condition=condition,index=j,expected=answer,
                                 full=free["ids"]==gold,first=free["ids"][:1]==gold[:1],**diag,**free)
            if parent_id(core)!=parent or not torch.equal(loop.w_projector,w):
                raise RuntimeError("Branch drift")
    loop.w_projector.copy_(old)
    if (voice.frozen(core)!=data["frozen"] or
            not all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK)):
        raise ValueError("Changed pathways")
    voice.record(stage="checked",seed=cfg["seed"],parent=parent,frozen=data["frozen"],
                 projector=voice.fingerprint(old))


if __name__=="__main__":
    main()
