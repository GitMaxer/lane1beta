"""Input-only matched calibration of a cohort shift. Disposable free-generation study.

This tests a single W on a specified domain. No answer or participant ID
enters the shift. It is not a training rule or a change to the live profile.
"""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch


def measure(core, io, cfg, prompt):
    loop=core.spiking_language_loop
    observed=[]
    raw=loop.cortical_features

    def trace(out,mode=None):
        x=raw(out,mode)
        if out.language_onset:
            observed.append((loop.last_spike_nonzero,x.detach().clone()))
        return x

    with patch.object(loop,"cortical_features",trace):
        io.voice.generate(core,prompt,cfg,1,continuous=True)
    (fresh,x),=observed
    return x if fresh else None


def calibrate(core,io,cfg,examples):
    import torch
    diffs=[]
    with core.evaluation_context():
        initial=core.export_language_dynamic_state()
        for original,new in examples:
            core.load_language_dynamic_state(initial)
            x=measure(core,io,cfg,original)
            core.load_language_dynamic_state(initial)
            y=measure(core,io,cfg,new)
            if x is not None and y is not None:
                diffs.append(y-x)
    if len(diffs)<2:
        raise ValueError("Insufficient matched onsets")
    delta=torch.stack(diffs).mean(0)
    if not torch.isfinite(delta).all() or not delta.norm():
        raise ValueError("Invalid measured drift")
    return delta,len(diffs)


def correct_onset(x, shift, *, onset, fresh):
    if not onset or not fresh:
        return x
    # Keep physical rates and the recurrent history in their original
    # coordinates. Only the current content, binding and product move.
    y=x.clone()
    y[:64]-=shift[:64]
    y[128:512]-=shift[128:512]
    return y


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","pairs","data","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh artifact")
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import scalable_learning as io
    if os.name=="nt":
        io.verify_job()
    import torch
    from scalable_role_probe import new_surface
    torch.set_grad_enabled(False)
    data=io.load(args.model)
    cfg=data["cfg"]
    core=io.voice.build(cfg)
    io.voice.restore(core,data,"native")
    training=io.voice.read(args.pairs)
    shift,n=calibrate(core,io,cfg,training)
    provenance=dict(profile=io.digest(args.model),stimuli=io.digest(args.pairs),
                    count=len(training),used=n,shift_sha=io.voice.fingerprint(shift))
    io.atomic(args.out,dict(**provenance,shift=shift))
    io.voice.record(stage="calibration",**provenance,parts=[float(p.norm()) for p in shift.split([64,64,256,128,4])])
    loop=core.spiking_language_loop
    step=loop.cortical_features
    applied=[]
    def adjusted(out,mode=None):
        x=step(out,mode)
        y=correct_onset(x,shift,onset=out.language_onset,fresh=loop.last_spike_nonzero)
        if out.language_onset:
            applied.append(x is not y)
        if x is not y:
            loop.last_feature_norm=float(y.norm())
        return y

    rows=io.voice.read(args.data)
    with core.evaluation_context(),patch.object(loop,"cortical_features",adjusted):
        for i,(prompt,answer) in enumerate(rows):
            stim=new_surface(prompt,"combined")
            r=io.voice.generate(core,stim,cfg,7,continuous=True)
            if len(applied)!=i+1:
                raise ValueError("Need one onset per response")
            gold=core.encode_text(answer)+[core.eos_token_id]
            io.voice.record(stage="trial",index=i,condition="combined",**r,gold=gold,
                            expected=answer,exact=gold==r["ids"],applied=applied[-1])
    if io.voice.frozen(core)!=data["frozen"] or io.voice.fingerprint(loop.w_projector)!=data["projector_sha"]:
        raise ValueError("Changed weights in evaluation")
    io.voice.record(stage="complete",sha=io.digest(args.out),queries=io.digest(args.data))


if __name__=="__main__":
    main()
