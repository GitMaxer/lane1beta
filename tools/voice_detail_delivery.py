"""Evaluate delivery changes only within the original recovery budget."""
from pathlib import Path
from itertools import groupby
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def run(d,n,mode):
    import torch
    import numpy as np
    from ziwago.cortex.afferent_delivery import delivery_experiment
    np.random.seed(n)
    data=read(d,"direct",n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    original=load(d,f"direct{n}")
    spec=select(original,"spec")[0]
    loop=core.spiking_language_loop
    require(spec["W"]==voice.fingerprint(loop.w_projector) and spec["cfg"]==cfg,
            "Not the same learned profile")
    voice.record(**spec,delivery=mode)
    for group,records in groupby(select(original,"free"),key=lambda row:row["group"]):
        with core.evaluation_context(),delivery_experiment(core,mode) as samples:
            require(start==marker(core),"Different initial state")
            moved=False
            for row in records:
                first=len(samples)
                result,steps=rollout(core,cfg,row["prompt"],spec["max_tokens"])
                changes=samples[first:]
                moved |= any(v["moved"]>0 for v in changes)
                if not moved:
                    require(result["ids"]==row["ids"] and result["ticks"]==row["ticks"]
                            and all(s["raster"]==r["raster"] and s["scores"]==r["scores"]
                                    for s,r in zip(steps,row["detail"],strict=True)),
                            "Unexpected pre-intervention divergence")
                for step in steps:
                    step.pop("x")
                    step.pop("unbound_population",None)
                require(max(result["ticks"])<=28,"Physical budget changed")
                interventions=[r for r in changes if r["moved"]>0]
                if mode.startswith("last-"):
                    require(all(v["final_window"] for v in interventions),"Premature delivery")
                voice.record(stage="free",group=group,index=row["index"],expected=row["expected"],
                             gold=row["gold"],exact=result["ids"]==row["gold"],detail=steps,
                             manipulated=moved,redistribution=interventions,
                             max_layer_error=max((v["layer_error"] for v in changes),default=0),
                             windows_observed=len(changes),**result)
        require(start==marker(core) and not loop.detail_trace.any() and not loop.detail_pending.any()
                and torch.equal(loop.w_projector,data["W"]) and voice.frozen(core)==data["frozen"],
                "State drift")
    voice.record(stage="checked",seed=n,arm=mode)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
