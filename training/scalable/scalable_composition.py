"""Known constituents, novel ordered pairs. Single, unrestricted physical SLL decoder."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace


def lessons(names=("Alice","Bob","David","Jack","Rose","Sam","Mary","Kate")):
    if len(set(names)) != 8 or len(names) != 8:
        raise ValueError("Need eight distinct participants")
    train, test = [], []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            group = test if (i-j)%8 in (1,7) else train
            group.append((f"{a} sent a book to {b}. Who received it and from whom?", f"{b} from {a}."))
    for rows in train, test:
        random.Random(705).shuffle(rows)
    return train, test


def questions(rows, alternate=False):
    """Cross the requested focus with role order. Corpus generation only."""
    examples = []
    for prompt, answer in rows:
        b, _, a = answer[:-1].split()
        fact = (f"Today {b} received a book from {a}." if alternate else
                f"Today {a} sent a book to {b}.")
        examples.extend([(fact+" Who received it and from whom?", answer),
                         (fact+" Who sent it and to whom?", f"{a} to {b}.")])
    random.Random(901).shuffle(examples)
    return examples


def orientation(core, training):
    """Only paired input sentences enter calibration. Ignore the question and output."""
    from ziwago.cognition.language.role_alignment import fit_alignment
    pairs = []
    for prompt, _ in training:
        words = prompt.split()
        a, b = words[0], words[5].rstrip(".")
        pairs.append((core.encode_text(f"Today {a} sent a book to {b}."),
                      core.encode_text(f"Today {b} received a book from {a}.")))
    return fit_alignment(pairs)


def capture(core, cfg, rows, io):
    tape = io.Tape(core, False)
    tokens = [core.encode_text(y)+[core.eos_token_id] for _,y in rows]
    with core.evaluation_context():
        io.voice.collect(core, cfg, rows, tokens, tape, True, observer=tape.receive, emit_trace=False)
    return dict(tape.save(), lengths=list(map(len,tokens)), rows=rows)


def fit(core, data):
    from ziwago.cognition.language.local_projector import LocalProjector
    loop = core.spiking_language_loop
    proj = LocalProjector(loop.d_features,loop.token_ids)
    proj.observe_batch(data["x"],data["y"],data["fresh"])
    idx, w, common = proj.solve_support()
    loop.w_projector.copy_(common.expand_as(loop.w_projector))
    loop.w_projector[:,idx] = w.to(loop.w_projector)
    return len(idx)


def teacher(core, io, arm, split, data):
    import torch
    loop = core.spiking_language_loop
    scores = data["x"] @ loop.w_projector
    selected = torch.tensor(loop.token_ids)[scores.argmax(1)]
    ok = (selected == data["y"]) & data["fresh"]
    pos = torch.cat([torch.arange(n) for n in data["lengths"]])
    by_position = [int(ok[pos==i].sum()) for i in range(int(pos.max())+1)]
    io.voice.record(stage="teacher",arm=arm,split=split,count=len(data["lengths"]),
                    correct=by_position,fresh=int(data["fresh"].sum()),positions=len(ok))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--cohort",choices=("first","second"),default="first")
    cli.add_argument("--limit",type=int,default=7)
    cli.add_argument("--cross",action="store_true")
    cli.add_argument("--paired-from",type=Path,help="reuse only the train observations of a crossed experiment")
    cli.add_argument("--sha256")
    a = cli.parse_args()
    if a.out.exists():
        cli.error("Use a new archive name")
    sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
    import scalable_learning as io
    if os.name == "nt":
        io.verify_job()
    import torch
    import numpy as np
    from scalable_assess import free
    from ziwago.cognition.language.query_preparation import fit_phase_map
    np.random.seed(a.seed)
    cfg = dict(seed=a.seed,width=256,columns=2,representation="coincidence",
               query_preparation_mode="phase",recovery=6,first_event=True)
    train, held = (lessons() if a.cohort=="first" else
                   lessons(("Paul","Mike","Jane","Alex","Peter","Anna","John","Tom")))
    started = time.monotonic()
    core = io.voice.build(cfg)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    original = train
    controls = {}
    if a.cross:
        controls = {"inverse":questions(held,True)}
        train, held = questions(train), questions(held)
    def convert(split):
        return [SimpleNamespace(prompt=p,answer=y) for p,y in split]
    with torch.no_grad():
        core.voice_phase_map = fit_phase_map(core,[p for p,_ in train])
        io.voice.record(stage="setup",cfg=cfg,vocabulary=len(loop.token_ids),train=len(train),
                        test=len(held),cohort=a.cohort,body=io.voice.frozen(core))
        if a.paired_from:
            if not a.cross or not a.sha256 or io.digest(a.paired_from)!=a.sha256:
                raise ValueError("Need the pinned crossed archive")
            source = io.load(a.paired_from)
            data = source["train"]
            if (source["cfg"]!=cfg or data["rows"]!=train or
                    any(not torch.equal(v, source["phase"][k]) for k,v in core.voice_phase_map.items())):
                raise ValueError("Train split, sensory calibration or configuration mismatch")
        else:
            data = capture(core,cfg,train,io)
        n = fit(core,data)
        teacher(core,io,"native","train",data)
        io.voice.record(stage="learned",support=n,elapsed=time.monotonic()-started)
        if a.paired_from:
            mapping = orientation(core,original)
            core.voice_phase_map = dict(core.voice_phase_map,alignment=mapping)
            options = dict(cfg,query_preparation_mode="paired")
            io.atomic(a.out,dict(parent=a.sha256,cfg=options,phase=core.voice_phase_map,
                                 projector=io.voice.fingerprint(loop.w_projector)))
            free(a,io,core,{"basis":{"cfg":options}},"paired",
                 cohorts={"inverse":convert(controls["inverse"])})
            io.voice.record(stage="complete",sha=io.digest(a.out),elapsed=time.monotonic()-started)
            return
        test = capture(core,cfg,held,io)
        if not set(test["y"].tolist()) <= set(data["y"][data["fresh"]].tolist()):
            raise ValueError("Unseen response BPE")
        teacher(core,io,"native","test",test)
        io.atomic(a.out,dict(cfg=cfg,train=data,test=test,phase=core.voice_phase_map))
        free(a,io,core,{"basis":{"cfg":cfg}},"native",cohorts={"test":convert(held)})
        if a.cross:
            mapping = orientation(core,original)
            for arm in ("unaligned","aligned","paired"):
                if arm != "unaligned":
                    core.voice_phase_map = dict(core.voice_phase_map,alignment=mapping)
                options = dict(cfg,query_preparation_mode="paired") if arm=="paired" else cfg
                free(a,io,core,{"basis":{"cfg":options}},arm,
                     cohorts={k:convert(v) for k,v in controls.items()})
        io.voice.record(stage="complete",sha=io.digest(a.out),elapsed=time.monotonic()-started)


if __name__=="__main__":
    main()
