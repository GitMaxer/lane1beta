"""Separate a shared sensory direction from input variation at the FF synapse.

This is a diagnostic on a disposable core. No production hooks or new weights.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_roles import first
from probe_voice_delivery import parent_id


def project(x, mean, arm):
    """Match per-sample input norm. Do not invent directions at zero."""
    import torch
    if arm not in ("residual","common"):
        raise ValueError(arm)
    direction = x-mean if arm=="residual" else mean.expand_as(x)
    length = direction.norm(dim=-1,keepdim=True)
    y = torch.where(length>0, direction/torch.where(length>0,length,1),0) * x.norm(dim=-1,keepdim=True)
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite projection")
    return y


def intervene(core,row,cfg,mean,arm):
    import torch
    stats=[]
    token = core._language_token_distribution
    def at_onset(*args,**kwargs):
        with ExitStack() as stack:
            for i,c in enumerate(core.moe_cortex.columns):
                def deliver(x,*a,_j=i,_original=c.w_ff.drive,**kw):
                    y=project(x,mean[_j],arm)
                    stats.append(dict(zone=_j,zero=bool(y.count_nonzero()==0),
                        norm_error=abs(float(y.norm()-x.norm())),
                        delta=float((y-x).norm())))
                    return _original(y,*a,**kw)
                stack.enter_context(patch.object(c.w_ff,"drive",deliver))
            return token(*args,**kwargs)
    with core.evaluation_context(),patch.object(core,"_language_token_distribution",at_onset):
        report,state=first(core,row,cfg)
    if len(stats)!=len(core.moe_cortex.columns)*len(report["ticks"]):
        raise RuntimeError("Missing or repeated intervention")
    return report,state,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    opt=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_grad_enabled(False)
    data=torch.load(opt.model,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    rows=voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    frames=opt.model.parent/(opt.model.stem+"_frames")
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    samples=[]
    for i in train:
        with np.load(frames/f"{i:03d}.npz") as f:
            samples.append(torch.from_numpy(f["ff_first"]))
    mean=torch.stack(samples).double().mean(0).float()
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    parent=parent_id(core)
    voice.record(stage="spec",train=train,mean=voice.fingerprint(mean),cfg=cfg,parent=parent)
    for j,row in enumerate(rows):
        if j in train:
            continue
        with np.load(frames/f"{j:03d}.npz") as f:
            ref={k:voice.fingerprint(torch.from_numpy(f[k])) for k in ("ff_first","query","pole")}
        for arm in ("residual","common"):
            report,state,stats=intervene(core,row,cfg,mean,arm)
            if parent!=parent_id(core) or any(ref[k]!=report["hashes"][k] for k in ref):
                raise ValueError("Unpaired prompt, raw afferents, or state")
            voice.record(stage="component",arm=arm,index=j,first=report,
                         cells=state["fired"].nonzero().tolist(),calls=len(stats),
                         zeros=sum(s["zero"] for s in stats),
                         max_norm_error=max(s["norm_error"] for s in stats),
                         min_delta=min(s["delta"] for s in stats))
    if voice.frozen(core)!=data["frozen"] or not torch.equal(core.spiking_language_loop.w_projector,data["W"]):
        raise RuntimeError("Weight drift")
    voice.record(stage="checked",parent=parent,frozen=data["frozen"],
                 projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
