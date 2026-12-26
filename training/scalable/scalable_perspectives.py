"""Paired role-order experiments with the full physical SLL decoder.

Only the training split of a pinned capture may enter calibration. Event
pairs are teaching metadata. The runtime sees only the current prompt.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

FOCI = {"sender":"sent it and to whom?", "recipient":"received it and from whom?"}


def _group(rows, prompt):
    facts = {}
    for row in rows:
        fact, sep, suffix = prompt(row).partition(". Who ")
        if not fact or not sep or suffix not in FOCI.values():
            raise ValueError("Unexpected perspective question")
        group = facts.setdefault(fact, {})
        if suffix in group:
            raise ValueError("Duplicate event perspective")
        group[suffix] = row
    if not facts or any(len(group) != 2 for group in facts.values()):
        raise ValueError("Incomplete event perspectives")
    return facts


def paired_schedule(rows, order):
    if order not in FOCI:
        raise ValueError("Invalid order")
    first = FOCI[order]
    second = next(s for s in FOCI.values() if s != first)
    return [pair[key] for pair in _group(rows,lambda row:row[0]).values()
            for key in (first,second)]


def paired_stats(rows):
    facts = _group(rows,lambda r:r["prompt"])
    correct = Counter()
    failures = Counter()
    both = 0
    for pair in facts.values():
        hits = 0
        for role,suffix in FOCI.items():
            r = pair[suffix]
            if not r["gold"]:
                raise ValueError("Missing complete reference")
            mismatch = next((i for i,(a,b) in enumerate(
                itertools.zip_longest(r["ids"],r["gold"],fillvalue=object()),1) if a!=b),None)
            if mismatch is None:
                correct[role]+=1
                hits+=1
            else:
                failures[mismatch]+=1
        both+=int(hits==2)
    return dict(count=len(facts),exact=sum(correct.values()),both=both,
                sender=correct["sender"],recipient=correct["recipient"],first_error=dict(failures))


def fit_contrast(prompts, features, fresh, lengths):
    """Apply the existing role-product map to paired, fresh onsets only.

    The native onset population is replaced. No history coordinate changes,
    so later rows in this frozen epoch need no teacher replay.
    """
    import torch
    from ziwago.cognition.language.role_product import fit_product, role_product
    if (len(prompts)!=len(lengths) or any(type(n)!=int or n<=0 for n in lengths)
            or features.shape != (sum(lengths),516) or fresh.shape!=(len(features),)
            or fresh.dtype!=torch.bool or not torch.isfinite(features).all()):
        raise ValueError("Invalid training tape")
    starts = list(itertools.accumulate([0]+lengths[:-1]))
    pairs = _group(list(zip(prompts,starts)), lambda row:row[0])
    indices = torch.tensor([[pair[s][1] for s in FOCI.values()] for pair in pairs.values()],
                           dtype=torch.long,device=features.device)
    fields=features[indices,:64]
    valid=fresh[indices].all(1) & fields.ne(0).any(2).all(1)
    basis=fit_product(fields[valid])
    x=features.clone()
    for i in starts:
        if fresh[i]:
            x[i,384:512] = role_product(features[i,:64],basis)
    return basis,x,int(valid.sum())


def assess(core, io, cfg, rows, order, arm, limit):
    import torch
    loop=core.spiking_language_loop
    arranged = (rows if order in ("isolated","mixed") else paired_schedule(rows,order))
    output=[]
    base_tick=core.chemistry.tick
    def trial(prompt):
        # This boundary deliberately has no target argument. Record the
        # first local code for causal comparisons without steering decoding.
        step=loop.step
        choices=[]
        onset={}
        def trace(*a,**kw):
            scores,out=step(*a,**kw)
            if out.language_onset:
                if onset:
                    raise ValueError("Repeated onset")
                onset.update(first_ticks=list(loop.last_mesh_vector_tick_ids),
                             afferent=io.voice.fingerprint(loop.last_features[:64]),
                             pattern=io.voice.fingerprint(loop.last_features),
                             winner_raster=io.voice.fingerprint(*[f.mesh_final_source for f in out.zone_event_frames]))
            if loop.last_spike_nonzero:
                torch.testing.assert_close(scores,loop.last_features@loop.w_projector)
                choices.append(loop.token_ids[int(scores.topk(1).indices[0])])
            return scores,out
        before=core.chemistry.tick
        with patch.object(loop,"step",trace):
            reply=io.voice.generate(core,prompt,cfg,limit,continuous=True)
        if choices!=reply["ids"] or not onset or core.chemistry.tick!=core.moe_cortex.global_clock_tick:
            raise ValueError("Decoder or clock mismatch")
        return dict(**reply,**onset,before=before,after=core.chemistry.tick)

    with core.evaluation_context():
        reset = core.export_language_dynamic_state() if order=="isolated" else None
        for prompt, answer in arranged:
            if reset is not None:
                core.load_language_dynamic_state(reset)
                if core.chemistry.tick!=base_tick:
                    raise ValueError("Branch drift")
            reply=trial(prompt)
            gold=core.encode_text(answer)+[core.eos_token_id]
            row=dict(**reply,gold=gold,expected=answer,exact=gold==reply["ids"])
            io.voice.record(stage="free",order=order,arm=arm,**row)
            output.append(row)
    if base_tick!=core.chemistry.tick:
        raise ValueError("Missing evaluation rollback")
    io.voice.record(stage="summary",order=order,arm=arm,**paired_stats(output))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True,help="crossed .pt with adjacent original log")
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--arm",choices=("base","contrast"),required=True)
    parser.add_argument("--order",nargs="+",choices=("mixed","sender","recipient","isolated"),
                        default=["mixed","isolated","sender","recipient"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--export-only",action="store_true",
                        help="Publish a compact, full-vocabulary mesh_voice profile without another evaluation")
    args=parser.parse_args()
    if args.out.exists() or len(set(args.order))!=len(args.order):
        parser.error("Choose a fresh artifact and distinct orders")
    sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
    import scalable_learning as io
    import scalable_composition as comp
    if os.name=="nt":
        io.verify_job()
    if io.digest(args.capture)!=args.sha256:
        raise ValueError("Unexpected capture digest")
    # Use provenance only. No test logits, answers or stored test features.
    with args.capture.with_suffix(".log").open(encoding="utf-8") as f:
        setup,=[json.loads(line) for line in f if line.startswith('{"stage": "setup",')]
    import numpy as np
    import torch
    from ziwago.cognition.language.query_preparation import fit_phase_map
    cfg=setup["cfg"]
    if (cfg["representation"]!="coincidence" or cfg["query_preparation_mode"]!="phase"
            or setup["cohort"] not in ("first","second")):
        raise ValueError("Expected the frozen phase profile")
    seed=cfg["seed"]
    np.random.seed(seed)
    torch.set_grad_enabled(False)
    started=time.monotonic()
    original,held=(comp.lessons() if setup["cohort"]=="first" else
                   comp.lessons(("Paul","Mike","Jane","Alex","Peter","Anna","John","Tom")))
    training=comp.questions(original)
    core=io.voice.build(cfg)
    loop=core.spiking_language_loop
    if args.arm=="contrast":
        loop.select_onset_code("role-product")
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    source=io.load(args.capture)
    data=source["train"]
    prompts=[p for p,_ in training]
    phase=fit_phase_map(core,prompts)
    if (setup["body"]!=io.voice.frozen(core) or setup["vocabulary"]!=len(loop.token_ids)
            or cfg!=source["cfg"] or training!=data["rows"] or set(phase)!=set(source["phase"])
            or any(not torch.equal(v,source["phase"][k]) for k,v in phase.items())):
        raise ValueError("Physical profile, training split or sensory calibration changed")
    targets=[core.encode_text(y)+[core.eos_token_id] for _,y in training]
    if (data["lengths"]!=list(map(len,targets)) or
            data["y"].tolist()!=list(itertools.chain.from_iterable(targets))):
        raise ValueError("Invalid training labels")
    core.voice_phase_map=dict(phase,alignment=comp.orientation(core,original))
    n_pairs=None
    if args.arm=="contrast":
        loop.role_basis,x,n_pairs=fit_contrast(prompts,data["x"],data["fresh"],data["lengths"])
        data=dict(data,x=x)
    support=comp.fit(core,data)
    w=io.voice.fingerprint(loop.w_projector)
    options=dict(cfg,query_preparation_mode="paired",
                 onset_code="role-product" if args.arm=="contrast" else "native")
    payload=dict(parent=args.sha256,frozen=setup["body"],cfg=options,
                 phase_map=core.voice_phase_map,projector_sha=w,architecture_id=loop.architecture_id)
    if args.arm=="contrast":
        payload["role_basis"]=loop.role_basis
    if args.export_only:
        from scalable_reduce import unpack
        counts=torch.bincount(data["y"][data["fresh"]],minlength=len(loop.token_ids))
        if loop.token_ids!=list(range(len(counts))):
            raise ValueError("Publishing requires a contiguous BPE vocabulary")
        active=counts.nonzero().flatten()
        missing=(counts==0).nonzero().flatten()
        if not len(missing):
            raise ValueError("Expected a limited training support for this profile")
        decoder=dict(format="zsl-1",ids=loop.token_ids,active=active,counts=counts[active],
                     W=loop.w_projector[:,active],basis={"features":loop.d_features},
                     unseen=loop.w_projector[:,missing[:1]])
        if not torch.equal(unpack(decoder,"cpu"),loop.w_projector):
            raise ValueError("The folded projection must reconstruct exactly")
        payload.update(format="mesh-voice-paired-1",decoder=decoder,tokenizer=core.tokenizer_sha256,
                       memory={k:getattr(core.dendritic_plateau_readout,k).clone() for k in io.voice.BANK})
    else:
        # Keep the original metadata-only audit file schema.
        payload["body"]=payload.pop("frozen")
        payload.setdefault("role_basis",None)
    io.atomic(args.out,payload)
    io.voice.record(stage="calibrated",seed=seed,arm=args.arm,cfg=options,support=support,
                    matched_pairs=n_pairs,projector_sha=w,body=setup["body"],
                    vocabulary=len(loop.token_ids),parent=args.sha256)
    comp.teacher(core,io,args.arm,"train",data)
    for order in ([] if args.export_only else args.order):
        assess(core,io,options,comp.questions(held,True),order,args.arm,7)
        if io.voice.frozen(core)!=setup["body"] or w!=io.voice.fingerprint(loop.w_projector):
            raise ValueError("Evaluation changed the model")
    io.voice.record(stage="complete",sha=io.digest(args.out),elapsed=time.monotonic()-started)


if __name__=="__main__":
    main()
