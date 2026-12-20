"""Run old prompts as whole sessions so drift after a changed decision is visible."""
from pathlib import Path
from itertools import groupby
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def run(d,n,arm):
    import torch
    import numpy as np
    np.random.seed(n)
    data=read(d,arm,n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    loop=core.spiking_language_loop
    start=marker(core)
    voice.record(stage="spec",arm=arm,seed=n,ids=loop.token_ids,cfg=cfg,max_tokens=10,
                 beam=1,branch=1,ngrams=False,start=start,W=voice.fingerprint(loop.w_projector))
    prev=d.parent/"voice_event_focus"
    for task in ("focus","longer","independent","names"):
        old=select(load(prev,f"{task}_axis{n}"),"free")
        require(len(old)==32,"Missing prompts")
        for group,rows in groupby(old,key=lambda r:r["group"]):
            with core.evaluation_context():
                require(start==marker(core),"Different parent")
                for row in rows:
                    result,steps=rollout(core,cfg,row["prompt"],10)
                    gold=core.encode_text(row["expected"])+[core.eos_token_id]
                    require(gold==row["gold"],"BPE changed")
                    for s in steps:
                        x=s.pop("x")
                        s.pop("unbound_population",None)
                        s["detail_norm"]=float(x[516:].norm())
                    voice.record(stage="legacy",task=task,group=group,index=row["index"],expected=row["expected"],
                                 gold=gold,exact=result["ids"]==gold,prior=row["exact"],detail=steps,**result)
            require(start==marker(core) and not loop.detail_trace.any() and not loop.detail_pending.any()
                    and torch.equal(loop.w_projector,data["W"]) and voice.frozen(core)==data["frozen"],
                    "Session state leakage")
    voice.record(stage="checked",seed=n,arm=arm)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
