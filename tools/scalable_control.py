"""One source intervention at a time on the same saved post-learning organism."""
from itertools import islice
from pathlib import Path
import argparse
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io


def synapses(core):
    out={}
    loop=core.spiking_language_loop
    out["E"]=loop.mesh_vector_encoder
    out["T"]=loop.temporal_encoder
    mesh=core.moe_cortex.synaptic_mesh
    out["Z"]=mesh.zone_connection_weights
    out["R"]=mesh.recurrent_connection_weights
    for i,c in enumerate(core.moe_cortex.columns):
        for name in ("w_ff","w_fb","w_rec"):
            syn=getattr(c,name)
            for k in ("w_slow","w_fast"):
                out[f"{i}.{name}.{k}"]=getattr(syn,k)
    return out


def main():
    if os.name=="nt":
        io.verify_job()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--live",type=Path,required=True)
    cli.add_argument("--rebase",type=Path,required=True)
    cli.add_argument("--track",type=int,default=3)
    cli.add_argument("--limit",type=int,default=8)
    a=cli.parse_args()
    if min(a.track,a.limit)<1:
        cli.error("Positive probe limits required")
    import torch
    from scalable_assess import rows_for, free
    from scalable_reduce import unpack
    state=io.load(a.live)
    model=io.load(a.model)
    refit=io.load(a.rebase)
    if (io.digest(a.source)!=model["plan"]["source"] or state["fit"]!=io.digest(a.model)
            or refit["parent"]!=io.digest(a.live) or refit["fit"]!=state["fit"]
            or refit["format"]!="zsl-rebase-1" or refit["ids"]!=model["ids"]
            or refit["tick"]!=state["tick"]):
        raise ValueError("Non-matching lineage")
    cfg=model["basis"]["cfg"]
    core=io.voice.build(cfg)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    if io.signature(core,cfg)!=model["basis"]:
        raise ValueError("Basis changed")
    old=list(islice(rows_for(a,io,model,"train"),a.track))
    held=list(islice(rows_for(a,io,model,"heldout"),a.track))
    base_w=unpack(model,"cpu")
    updated=refit["unseen"].expand_as(base_w).clone()
    updated[:,refit["active"]]=refit["W"]
    with torch.no_grad():
        init={k:v.clone() for k,v in synapses(core).items()}
        core.load_runtime_state(state.pop("runtime"))
        if io.signature(core,cfg)!=refit["basis"]:
            raise ValueError("Rebase anchored at a different body")
        current=synapses(core)
        wake={k:v.clone() for k,v in current.items()}
        io.voice.record(stage="body_delta",weight_norms={k:float((v-init[k]).norm()) for k,v in wake.items()})
        # No writes to any external checkpoint. The intervention keeps tick,
        # chemistry, traces, router, CA3, replay and the old W matched.
        core.spiking_language_loop.w_projector.copy_(base_w)
        for label,reset in (("live",set()),("initial_ETZR",set("ETZR")),
                            ("initial_cortical",set(init)-set("ETZR")),("initial_both",set(init))):
            for k,v in synapses(core).items():
                v.copy_(init[k] if k in reset else wake[k])
            free(a,io,core,model,label,cohorts={"old":old})
        for k,v in synapses(core).items():
            v.copy_(wake[k])
        core.spiking_language_loop.w_projector.copy_(updated)
        free(a,io,core,model,"rebase_restore",cohorts={"old":old,"heldout":held})
        # Shift the starting physiology of the old probes using unlabeled
        # input from the training split, never a held-out answer or cue.
        warm=list(islice(rows_for(a,io,model,"train"),a.track,a.track+1))
        if warm:
            free(a,io,core,model,"rebase_shifted",cohorts={"warm_then_old":warm+old})


if __name__=="__main__":
    main()
