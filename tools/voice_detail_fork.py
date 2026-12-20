"""Intervene on late windows without contamination by earlier interventions."""
from pathlib import Path
from itertools import groupby
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def run(d,n):
    import torch
    import numpy as np
    from ziwago.cortex.afferent_delivery import delivery_experiment
    np.random.seed(n)
    data=read(d,"direct",n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    ref=load(d,f"direct{n}")
    spec=select(ref,"spec")[0]
    width=core.life.cfg.ticks_per_token
    bound=width*cfg["recovery"]
    require(spec["W"]==voice.fingerprint(core.spiking_language_loop.w_projector),"Mismatched W")
    voice.record(**spec,through=bound,budget=bound+width)
    for group,rows in groupby(select(ref,"free"),key=lambda r:r["group"]):
        with core.evaluation_context():
            for row in rows:
                baseline=row["detail"]
                first=next((i for i,s in enumerate(baseline) if len(s["ticks"])>bound),None)
                if first is not None:
                    parent=marker(core)
                    for mode in ("last-arbor","last-cohort"):
                        with core.evaluation_context(),delivery_experiment(core,mode) as samples:
                            require(marker(core)==parent,"Different entry")
                            result,steps=rollout(core,cfg,row["prompt"],spec["max_tokens"])
                            require(len(steps)>first and all(
                                s["raster"]==r["raster"] and s["scores"]==r["scores"]
                                for s,r in zip(steps[:first],baseline[:first],strict=True)),
                                "Changed before final window")
                            moved=[v for v in samples if v["moved"]>0]
                            require(all(v["final_window"] for v in moved) and
                                    max(result["ticks"])<=bound+width,"Changed budget")
                            voice.record(stage="fork",arm=mode,index=row["index"],group=group,parent=parent,
                                         first=first,gold=row["gold"],exact=result["ids"]==row["gold"],
                                         prior=row["finish"],prior_exact=row["exact"],prior_ids=row["ids"],
                                         redistribution=moved,**result)
                        require(marker(core)==parent,"Fork drift")
                result,steps=rollout(core,cfg,row["prompt"],spec["max_tokens"])
                require(all(result[k]==row[k] for k in ("ids","spikes","ticks","finish"))
                        and all(s["raster"]==r["raster"] and s["scores"]==r["scores"]
                                for s,r in zip(steps,baseline,strict=True)),"Unchanged branch drift")
        require(marker(core)==start and torch.equal(data["W"],core.spiking_language_loop.w_projector)
                and voice.frozen(core)==data["frozen"],"Parent drift")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
