"""Cross the SLL synapses with the rest of the living system, then rebuild on train only."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import argparse
from itertools import islice
from pathlib import Path
import os
import sys
import time

sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import scalable_learning as io


def main():
    if os.name=="nt":
        io.verify_job()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--live",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--track",type=int,default=3)
    parser.add_argument("--limit",type=int,default=8)
    a=parser.parse_args()
    if a.track<1 or a.limit<1 or a.out.exists():
        parser.error("Need positive budgets and a new destination")
    import torch
    from scalable_assess import free,rows_for
    from scalable_reduce import unpack,validate
    from ziwago.cognition.language.local_projector import LocalProjector
    model=io.load(a.model)
    cfg,plan=model["basis"]["cfg"],model["plan"]
    state=io.load(a.live)
    if (state["format"]!="zsl-wake-1" or state["fit"]!=io.digest(a.model)
            or state["source"]!=io.digest(a.source) or state["source"]!=plan["source"]
            or state["wave"]!=1 or plan["world"]!=1):
        raise ValueError("Requires a corresponding first wake and single stream")
    core=io.voice.build(cfg)
    loop=core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    if io.signature(core,cfg)!=model["basis"] or model["ids"]!=loop.token_ids:
        raise ValueError("Representation mismatch")
    old_w=unpack(model,"cpu")
    runtime=state.pop("runtime")
    new_w=runtime["spiking_language_loop"]["w_projector"].clone()
    if io.voice.fingerprint(new_w)!=state["weights"]["W"]:
        raise ValueError("Invalid live projector")
    cursor=0
    for i,(name,sha) in enumerate(sorted(model["ledger"].items())):
        path=a.directory/name
        if io.digest(path)!=sha:
            raise ValueError("Training shard changed")
        shard=io.load(path)
        validate(shard,plan,i,0,cursor,io.key)
        cursor=shard["cursor"]
    new=[]
    for row in io.records(a.source,split="train",start=cursor):
        if row.cursor>state["cursor"]:
            break
        if not 2<=len(core.encode_text(row.answer))<=plan["chunk"]:
            continue
        if plan["short"] and (len(row.answer)>32 or len(row.prompt)>100 or "\n" in row.prompt):
            continue
        new.append(row)
    if not new or new[-1].cursor!=state["cursor"]:
        raise ValueError("Unreproducible live boundary")
    old=list(islice(rows_for(a,io,model,"train"),a.track))
    held=list(islice(rows_for(a,io,model,"heldout"),a.track))
    if not old or not held:
        raise ValueError("Missing controls")
    io.voice.record(stage="intervention",old=len(old),new=len(new),heldout=len(held),
                    W_delta=float((new_w-old_w).norm()),old_W_norm=float(old_w.norm()))
    def probe(name,w,check=False):
        core.spiking_language_loop.w_projector.copy_(w)
        cohorts={"old":old,"new":new[:a.track]}
        if check:
            cohorts["heldout"]=held
        free(a,io,core,model,name,cohorts=cohorts)

    with torch.no_grad():
        probe("initial_body_old_W",old_w)
        probe("initial_body_wake_W",new_w)
        core.load_runtime_state(runtime)
        del runtime
        loop=core.spiking_language_loop
        mesh=core.moe_cortex.synaptic_mesh
        for k,arrays in dict(E=[loop.mesh_vector_encoder],T=[loop.temporal_encoder],
               Z=[mesh.zone_connection_weights],R=[mesh.recurrent_connection_weights],
               fast=[c.w_ff.w_fast for c in core.moe_cortex.columns],
               slow=[c.w_ff.w_slow for c in core.moe_cortex.columns]).items():
            if io.voice.fingerprint(*arrays)!=state["weights"][k]:
                raise ValueError("Changed "+k)
        if (core.chemistry.tick!=state["tick"] or core.moe_cortex.global_clock_tick!=state["tick"]
                or len(core.life.replay)!=state["pending"] or not torch.equal(loop.w_projector,new_w)):
            raise ValueError("Inconsistent live restore")
        probe("wake_body_old_W",old_w)
        probe("wake_body_wake_W",new_w,True)
        # Re-evaluate the training episodes on the changed representation.
        # Old sufficient statistics are invalid, including the old Gram.
        start=time.perf_counter()
        acc=LocalProjector(loop.d_features,loop.token_ids,ridge=model["ridge"])
        positions=fresh=0
        for records in (rows_for(a,io,model,"train"),iter(new)):
            while rows:=list(islice(records,plan["group_size"])):
                tape=io.Tape(core,False)
                with core.evaluation_context():
                    for row in rows:
                        for cue,tokens in io.episodes(core,row,plan["chunk"]):
                            io.voice.collect(core,cfg,[(cue,"")],[tokens],tape,True,
                                             observer=tape.receive,emit_trace=False)
                s=tape.save()
                positions+=len(s["y"])
                fresh+=acc.observe_batch(s["x"],s["y"],s["fresh"])
        idx,cols,common=acc.solve_support()
        fitted=common.expand(-1,len(loop.token_ids)).clone()
        fitted[:,idx]=cols
        io.atomic(a.out,dict(format="zsl-rebase-1",parent=io.digest(a.live),fit=io.digest(a.model),
            tick=state["tick"],active=idx,counts=acc.counts[idx],W=cols,unseen=common,
            gram=acc.gram,cross=acc.cross[:,idx],ids=loop.token_ids,basis=io.signature(core,cfg)))
        io.voice.record(stage="rebase",training_positions=positions,fresh=fresh,supported=len(idx),
                        elapsed=time.perf_counter()-start,sha256=io.digest(a.out))
        probe("wake_body_rebased_W",fitted,True)


if __name__=="__main__":
    main()
