"""Onset population margin and FF adaptation in real continuous generation."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from bind_voice_roles import trials
from probe_voice_delivery import parent_id
from voice_address_bounds import audit
from voice_local_adaptation import LocalAfferentReference


def instrument(core,ref,events):
    """Tap AFTER score construction, changing only direct FF during onset if requested."""
    import torch
    loop=core.spiking_language_loop
    real=loop.step
    def step(*args,**kw):
        deltas=[]
        with ExitStack() as stack:
            if not events and ref is not None:
                for i,c in enumerate(core.moe_cortex.columns):
                    def drive(x,*a,_j=i,_original=c.w_ff.drive,**kw):
                        y=ref.zone(_j,x)
                        deltas.append((float((x-y).norm()),abs(float(y.norm()-x.norm()))))
                        return _original(y,*a,**kw)
                    stack.enter_context(patch.object(c.w_ff,"drive",drive))
            scores,out=real(*args,**kw)
        if bool(out.language_onset)!=bool(not events):
            raise RuntimeError("Unexpected decoder boundary")
        if not events:
            frames=out.zone_event_frames
            if ref is not None and len(deltas)!=len(frames)*len(core.moe_cortex.columns):
                raise ValueError("Adaptation missed a tick")
            field=torch.stack([f.spikes_by_zone for f in frames])
            m=loop.last_mesh_population_bins.mean(0).clone()
            x=loop.last_features.clone()
            ids=list(loop.token_ids)
            torch.testing.assert_close(x@loop.w_projector,scores,atol=2e-6,rtol=1e-5)
            metrics=audit(x,loop.w_projector,m,loop.mesh_vector_encoder,loop.temporal_encoder,ids)
            events.append((dict(address=metrics,coverage=bool(loop.last_spike_nonzero),
                        onset_ticks=len(frames),fired=field.ne(0).any(0).nonzero().tolist(),
                        raster=voice.fingerprint(field),
                        norm_error=max((v[1] for v in deltas),default=None),
                        changed=sum(v[0]>0 for v in deltas),calls=len(deltas)),
                        x,m,frames[0].zone_afferents.clone()))
        return scores,out
    return patch.object(loop,"step",step)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("save",type=Path)
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    torch.set_grad_enabled(False)
    data=torch.load(args.profile,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    rows=voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    parent=parent_id(core)
    loop=core.spiking_language_loop
    dest=args.save
    dest.mkdir(exist_ok=False)
    ref=LocalAfferentReference()
    archive=args.profile.with_name(f"bind{cfg['seed']}.log")
    previous={r["prompt"]:r for line in archive.read_text(encoding="utf-8").splitlines()
              if line.startswith('{"stage": "binding"') and (r:=json.loads(line))["arm"]=="aligned"}
    if len(previous)!=32:
        raise ValueError("Incomplete continuous reference")
    def check():
        if (parent!=parent_id(core) or voice.frozen(core)!=data["frozen"]
                or not torch.equal(data["W"],loop.w_projector)
                or not all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                           for k in voice.BANK)):
            raise ValueError("Changed parent, decoder, or bank")
    def run(arm,block,index,prompt,answer):
        taps=[]
        with instrument(core,ref if arm=="adapt" else None,taps):
            result=voice.generate(core,prompt,cfg,1 if arm=="train" else 8,continuous=True)
        if arm=="base" and any(result[k]!=previous[prompt][k] for k in ("ids","spikes","ticks","poles")):
            raise ValueError("Observer changed free generation")
        (diag,x,m,ff),=taps
        if diag["coverage"] and result["ids"][:1]!=[diag["address"]["winner"]]:
            raise RuntimeError("Prediction differs from free choice")
        with (dest/f"{arm}_{block}_{index}.npz").open("xb") as f:
            np.savez_compressed(f,x=x.numpy(),mass=m.numpy(),ff=ff.numpy())
        gold=core.encode_text(answer)+[core.eos_token_id]
        voice.record(stage="onset",arm=arm,condition=block,index=index,target=gold[0],
                     expected=answer,first=result["ids"][:1]==gold[:1],
                     full=(result["ids"]==gold if arm!="train" else None),**diag,**result)
        return ff

    for j,r in enumerate(rows):
        if r["split"]=="train":
            with core.evaluation_context():
                ff=run("train","ref",j,r["prompt"],r["answer"])
            check()
            ref.observe(ff)
    with (dest/"reference.pt").open("xb") as f:
        torch.save(ref.state_dict(),f)
    ref=LocalAfferentReference.restore(torch.load(dest/"reference.pt",map_location="cpu",weights_only=True))
    snapshot=ref.state_dict()
    voice.record(stage="calibrated",seed=cfg["seed"],count=snapshot["count"],
                 mean=voice.fingerprint(snapshot["mean"]))
    for condition,(pairs,_) in trials(rows).items():
        for arm in ("base","adapt"):
            with core.evaluation_context():
                for j,(p,a) in enumerate(pairs):
                    run(arm,condition,j,p,a)
            check()
            if not torch.equal(ref.state_dict()["mean"],snapshot["mean"]):
                raise ValueError("Evaluation wrote the reference")
    voice.record(stage="checked",seed=cfg["seed"],parent=parent,frozen=data["frozen"],
                 projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
