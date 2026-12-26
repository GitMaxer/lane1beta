"""Train role-conditioned reads on paired training events. Evaluate free responses.

Teacher-only pairing identifies a continuation asking for the same participant
as the opposite onset. It never supplies a name, a role or a position to the
generator. Same-step counterfactuals are diagnostic. Only the normal W wins.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from contextlib import nullcontext
import itertools
import os
from pathlib import Path
import sys
from unittest.mock import patch


def teaching_pairs(data, decode):
    from scalable_perspectives import _group
    starts = list(itertools.accumulate([0] + data["lengths"][:-1]))
    rows = [(p, i, n) for (p, _), i, n in zip(data["rows"], starts, data["lengths"], strict=True)]
    y = data["y"].tolist()
    groups = _group(rows, lambda r:r[0])
    for group in groups.values():
        for (_, i, n), (_, j, _) in itertools.permutations(group.values()):
            # BPE differs with leading whitespace. Compare observed surfaces
            # only during fitting. Ambiguous or multi-token targets are out of scope.
            other = decode([y[j]]).strip()
            matches = [t for t in range(i+1, i+n) if decode([y[t]]).strip() == other]
            if not other or decode([y[i]]).strip() == other or len(matches) != 1:
                raise ValueError("This calibration needs two unambiguous single-BPE identities")
            yield i, n, matches[0]


def fit_read(core,data,x,ridge):
    """Supervised timing, on real training events only. Length is unrestricted."""
    import torch
    from ziwago.cognition.language.partner_trace import fit_gate, counterpart, scene_read, activation
    fresh=data["fresh"]
    trace=x.new_zeros((len(x),128))
    retrieve=torch.zeros_like(fresh)
    for i,n,j in teaching_pairs(data,core.decode_tokens):
        if fresh[i]:
            trace[i+1:i+n]=counterpart(x[i,384:512])
            retrieve[j]=True
    valid=fresh & trace.ne(0).any(1) & x[:,:128].ne(0).any(1)
    gate=fit_gate(x[valid],retrieve[valid],ridge)
    extension=scene_read(x,trace,gate)
    extension[~fresh]=0
    g=activation(x,gate)
    metrics=dict(ridge=ridge,events=int(valid.sum()),positive=int((valid & retrieve).sum()),
                 read_positive=float(g[valid & retrieve].mean()),read_negative=float(g[valid & ~retrieve].mean()))
    return gate,torch.cat((x,extension),dim=1),metrics


def compact(loop,data):
    import torch
    counts=torch.bincount(data["y"][data["fresh"]],minlength=len(loop.token_ids))
    active=counts.nonzero().flatten()
    missing=(counts==0).nonzero().flatten()
    if not len(missing) or loop.token_ids!=list(range(len(counts))):
        raise ValueError("Expected contiguous BPE with an unseen tail")
    return dict(format="zsl-1",ids=loop.token_ids,active=active,counts=counts[active],
                W=loop.w_projector[:,active],basis={"features":loop.d_features},
                unseen=loop.w_projector[:,missing[:1]])


def fit(core, io, parent, data):
    import torch
    from scalable_perspectives import fit_contrast
    from scalable_composition import fit as fit_w
    from ziwago.cognition.language.local_projector import LocalProjector
    loop=core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    if io.voice.frozen(core)!=parent["frozen"] or core.tokenizer_sha256!=parent["tokenizer"]:
        raise ValueError("Different neural or lexical basis")
    fresh=data["fresh"]
    prompts=[p for p,_ in data["rows"]]
    labels=[core.encode_text(y)+[core.eos_token_id] for _,y in data["rows"]]
    if data["lengths"]!=list(map(len,labels)) or data["y"].tolist()!=list(itertools.chain(*labels)):
        raise ValueError("Mismatched training tape")
    basis,x,pairs=fit_contrast(prompts,data["x"],fresh,data["lengths"])
    if set(basis)!=set(parent["role_basis"]) or any(
            not torch.equal(t,parent["role_basis"][k]) for k,t in basis.items()):
        raise ValueError("Paired event basis changed")
    ridge=LocalProjector(loop.d_features,loop.token_ids).ridge
    gate,expanded,metrics=fit_read(core,data,x,ridge)
    support=fit_w(core,dict(data,x=expanded))
    decoder=compact(loop,data)
    io.voice.record(stage="fit",support=support,vocabulary=len(loop.token_ids),pairs=pairs,**metrics)
    return dict(parent,decoder=decoder,architecture_id=loop.architecture_id,partner_gate=gate,
                projector_sha=io.voice.fingerprint(loop.w_projector),
                cfg=dict(parent["cfg"],onset_code="scene-continuity"))


def reply(core,io,cfg,prompt,*,limit=7):
    import torch
    loop=core.spiking_language_loop
    step=loop.step
    register=None
    steps=[]
    def trace(*a,**kw):
        nonlocal register
        scores,out=step(*a,**kw)
        if out.language_onset:
            if register is not None:
                raise ValueError("Repeated onset")
            register=loop.partner_trace.clone()
        if register is None or not torch.equal(register,loop.partner_trace):
            raise ValueError("Identity changed after onset")
        if loop.last_spike_nonzero:
            x=loop.last_features
            # Read-only ablations on exactly the chosen trajectory.
            def winner(v):
                return loop.token_ids[int(v.topk(1).indices[0])]
            actual=winner(scores)
            record=dict(actual=actual,identity=float(x[516:644].norm()),order=float(x[644:].norm()))
            for name,start,end in (("no_identity",516,644),("no_order",644,772),("no_scene",516,772)):
                if not x[start:end].count_nonzero():
                    record[name]=actual
                    continue
                z=x.clone()
                z[start:end]=0
                record[name]=winner(z@loop.w_projector)
            steps.append(record)
        return scores,out
    with patch.object(loop,"step",trace):
        result=io.voice.generate(core,prompt,cfg,limit,continuous=True)
    if (register is None or [i["actual"] for i in steps]!=result["ids"]
            or core.chemistry.tick!=core.moe_cortex.global_clock_tick):
        raise ValueError("Decoder or physical clock mismatch")
    return dict(result,choices=steps,trace_sha=io.voice.fingerprint(register))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("profile","capture","data","drift","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Provide a new output file")
    sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
    import scalable_learning as io
    if os.name=="nt":
        io.verify_job()
    import numpy as np
    import torch
    from scalable_role_probe import new_surface
    from scalable_role_drift import correct_onset
    torch.set_grad_enabled(False)
    parent=io.load(args.profile)
    if (parent["cfg"]["onset_code"]!="role-product" or parent["parent"]!=io.digest(args.capture)
            or parent["format"]!="mesh-voice-paired-1"):
        raise ValueError("Expected the matching paired role profile")
    cfg=dict(parent["cfg"],onset_code="scene-continuity")
    np.random.seed(cfg["seed"])
    core=io.voice.build(cfg)
    payload=fit(core,io,parent,io.load(args.capture)["train"])
    payload["base_profile"]=io.digest(args.profile)
    io.atomic(args.out,payload)
    io.voice.restore(core,io.load(args.out),"native")
    drift=io.load(args.drift)
    if drift["profile"]!=payload["base_profile"] or io.voice.fingerprint(drift["shift"])!=drift["shift_sha"]:
        raise ValueError("Invalid matched shift")
    loop=core.spiking_language_loop
    raw=loop.cortical_features
    def adjusted(out,mode=None):
        x=raw(out,mode)
        y=correct_onset(x,drift["shift"],onset=out.language_onset,fresh=loop.last_spike_nonzero)
        if y is not x:
            loop.last_feature_norm=float(y.norm())
        return y
    io.voice.record(stage="profile",base=payload["base_profile"],model=io.digest(args.out),
                    drift=io.digest(args.drift),queries=io.digest(args.data),cfg=cfg)
    rows=io.voice.read(args.data)
    tick=core.chemistry.tick
    for cond in ("original","combined","adapted"):
        with core.evaluation_context(), (patch.object(loop,"cortical_features",adjusted)
                                         if cond=="adapted" else nullcontext()):
            for i,(prompt,answer) in enumerate(rows):
                stim=new_surface(prompt,"combined" if cond=="adapted" else cond)
                result=reply(core,io,cfg,stim)
                gold=core.encode_text(answer)+[core.eos_token_id]
                io.voice.record(stage="trial",index=i,condition=cond,**result,gold=gold,
                                expected=answer,exact=gold==result["ids"])
        if core.chemistry.tick!=tick or io.voice.fingerprint(loop.w_projector)!=payload["projector_sha"]:
            raise ValueError("Evaluation changed the starting state or W")


if __name__=="__main__":
    main()
