"""State diversity versus an equal-budget repeat of previous examples.

All body and context variants use training prompts only. Neither arm changes
the decoder vocabulary, scores, chemistry, physical clock or event rules.
"""
from pathlib import Path
from itertools import islice
import argparse
import sys
import os

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io


def main():
    if os.name=="nt":
        io.verify_job()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    for k in ("source","model","live","rebase","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--limit",type=int,default=8)
    cli.add_argument("--track",type=int,default=3)
    a=cli.parse_args()
    if a.out.exists() or min(a.limit,a.track)<1:
        cli.error("Need positive budgets and a new output file")
    import torch
    from scalable_assess import free,rows_for
    from scalable_reduce import rebase_weights
    from ziwago.cognition.language.local_projector import LocalProjector
    model=io.load(a.model)
    state=io.load(a.live)
    anchor=io.load(a.rebase)
    cfg,plan=model["basis"]["cfg"],model["plan"]
    if (io.digest(a.source)!=plan["source"] or state["fit"]!=io.digest(a.model)
            or state["wave"]!=1 or plan["world"]!=1 or anchor.get("augmentation")):
        raise ValueError("This comparator requires the first unaugmented rebase")
    for name,digest in model["ledger"].items():
        if io.digest(a.directory/name)!=digest:
            raise ValueError("Training provenance mismatch")
    core=io.voice.build(cfg)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    if io.signature(core,cfg)!=model["basis"]:
        raise ValueError("Version drift")
    with torch.no_grad():
        core.load_runtime_state(state.pop("runtime"))
        loop=core.spiking_language_loop
        base=rebase_weights(anchor,io.digest(a.live),state["fit"],io.signature(core,cfg),
                            core.chemistry.tick,loop.token_ids)
        start=max(io.load(a.directory/name)["cursor"] for name in model["ledger"])
        new=[]
        for row in io.records(a.source,split="train",start=start):
            if row.cursor>state["cursor"]:
                break
            if not 2<=len(core.encode_text(row.answer))<=plan["chunk"]:
                continue
            if plan["short"] and (len(row.answer)>32 or len(row.prompt)>100 or "\n" in row.prompt):
                continue
            new.append(row)
        if not new or new[-1].cursor!=state["cursor"]:
            raise ValueError("Invalid live boundary")
        old=list(islice(rows_for(a,io,model,"train"),a.track+2))
        if len(old)<a.track+2:
            raise ValueError("Not enough distinct probes")
        # For each group replay one extra, unrelated train input without a
        # response label. Its generated answer never becomes a training target.
        warmers=(r for r in io.records(a.source,split="train",start=state["cursor"])
                 if len(r.prompt)<=100 and "\n" not in r.prompt)
        offsets=[]
        accumulated=LocalProjector(loop.d_features,loop.token_ids,ridge=model["ridge"])
        loop.w_projector.copy_(base)
        for examples in (rows_for(a,io,model,"train"),iter(new)):
            while rows:=list(islice(examples,plan["group_size"])):
                warmer=next(warmers)
                offsets.append(warmer.cursor)
                tape=io.Tape(core,False)
                with core.evaluation_context():
                    io.voice.generate(core,warmer.prompt,cfg,a.limit,continuous=True)
                    for row in rows:
                        for cue,tokens in io.episodes(core,row,plan["chunk"]):
                            io.voice.collect(core,cfg,[(cue,"")],[tokens],tape,True,
                                             observer=tape.receive,emit_trace=False)
                s=tape.save()
                accumulated.observe_batch(s["x"],s["y"],s["fresh"])
        idx=anchor["active"]
        old_n=int(anchor["counts"].sum())
        new_n=int(accumulated.counts.sum())
        io.voice.record(stage="variation",anchor_events=old_n,shifted_events=new_n,
                        warmers=offsets,anchor_support=len(idx),
                        shifted_support=int((accumulated.counts>0).sum()))
        repeat=LocalProjector(loop.d_features,loop.token_ids,ridge=model["ridge"])
        for acc,times in ((repeat,2),(accumulated,1)):
            acc.gram.add_(anchor["gram"],alpha=times)
            acc.cross.index_add_(1,idx,anchor["cross"],alpha=times)
            acc.counts.index_add_(0,idx,anchor["counts"],alpha=times)
        def solve(acc):
            active,w,common=acc.solve_support()
            full=common.expand_as(base).clone()
            full[:,active]=w
            return full,dict(gram=acc.gram,active=active,W=w,unseen=common,
                             cross=acc.cross[:,active],counts=acc.counts[active])
        same,_=solve(repeat)
        varied,update=solve(accumulated)
        io.atomic(a.out,dict(anchor,**update,augmentation={"contexts":offsets,"base":io.digest(a.rebase)}))
        held=list(islice(rows_for(a,io,model,"heldout"),a.track))
        for name,w in (("repeat",same),("varied",varied)):
            loop.w_projector.copy_(w)
            free(a,io,core,model,name,cohorts={
                "old":old[:a.track],"new":new[:a.track],
                "offset_A":[old[a.track]]+old[:a.track],
                "offset_B":[old[a.track+1]]+old[:a.track],"heldout":held})
        io.voice.record(stage="variation_complete",sha256=io.digest(a.out))


if __name__=="__main__":
    main()
