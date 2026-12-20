"""Passive replay of a free series, disambiguating silent physical events.

All cellular diagnostics come from the production comparator. Trace outputs
are suppressed again before the column can consume them. Match logits,
selected tokens, event clocks and raster hashes against the uninstrumented run.
"""
from pathlib import Path
from unittest.mock import patch
from itertools import groupby
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def replay(d,n):
    import torch
    import numpy as np
    from ziwago.core.neuron import USNeuronPool
    np.random.seed(n)
    data=read(d,"direct",n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    owners={id(col.pyr):i for i,col in enumerate(core.moe_cortex.columns)}
    old=USNeuronPool.step
    calls={}
    def watch(pool,*a,**kw):
        if id(pool) not in owners:
            return old(pool,*a,**kw)
        original=kw.get("capture_refractory_dwell",False)
        kw["capture_refractory_dwell"]=True
        refractory=pool.refr>0
        cue=(a[0].abs()+a[1].abs())>=pool.wake_cue_threshold
        ready=pool.energy>=pool.theta_up_atp
        drained=pool.energy<pool.theta_down_atp
        out=old(pool,*a,**kw)
        s=out.refractory_dwell_summary
        require(s["valid"],"Invalid membrane sample")
        if not original:
            out.refractory_dwell_summary=None
        down=pool.down_phase_mask if pool.enable_elif_metabolic_gate else torch.zeros_like(refractory)
        free=~(down|refractory)
        gap=out.theta_eff-out.v_s_pre_reset
        supra=s["supra_count"]
        ref=s["refractory_blocked_supra_count"]
        met=s["metabolic_blocked_supra_count"]
        emitted=s["emitted_supra_count"]
        overlap=ref+met+emitted-supra
        require(0<=overlap<=min(ref,met) and emitted==int(out.s.count_nonzero()),
                "Unaccounted comparator loss")
        tick=int(core.moe_cortex.global_clock_tick)
        row=dict(tick=tick,zone=owners[id(pool)],cells=free.numel(),down=int(down.sum()),
                 ready_weak=int((down&ready&~cue).sum()),drained=int((down&drained).sum()),
                 wake=int(cue.sum()),free=int(free.sum()),emitted=emitted,
                 supra=supra,met_only=met-overlap,ref_only=ref-overlap,both=overlap,
                 atp=s["atp_before_mean"],ahp=s["ahp_conductance_used_mean"],
                 ca=s["ca_before_mean"],threshold=float(out.theta_eff.mean()),
                 best_gap=float(gap[free].min()) if free.any() else None,
                 input_max=float((a[0].abs()+a[1].abs()).max()),
                 cue_threshold=float(pool.wake_cue_threshold),exit_atp=float(pool.theta_up_atp))
        require((tick,row["zone"]) not in calls,"Duplicate physical observation")
        calls[tick,row["zone"]]=row
        return out
    source=load(d,f"direct{n}")
    require(select(source,"spec")[0]["W"]==voice.fingerprint(data["W"]),"Profile drift")
    with patch.object(USNeuronPool,"step",watch):
        for group,records in groupby(select(source,"free"),key=lambda row:row["group"]):
            with core.evaluation_context():
                for logged in records:
                    calls.clear()
                    result,steps=rollout(core,cfg,logged["prompt"],10)
                    require(all(result[k]==logged[k] for k in ("ids","ticks","finish","spikes","winners")),
                            "Behavior changed by observation")
                    for i,(before,step) in enumerate(zip(logged["detail"],steps,strict=True)):
                        require(all(before[k]==step[k] for k in ("raster","scores","ticks","active")),
                                "Trace mismatch")
                        ticks=step["ticks"]
                        selected=[row for (tick,_),row in calls.items() if tick in ticks]
                        require(len(selected)==len(ticks)*len(owners) and
                                sum(r["emitted"] for r in selected)==result["spikes"][i],
                                "Incomplete physiological sample")
                        sums={k:sum(r[k] for r in selected) for k in (
                            "cells","free","down","ready_weak","drained","wake","supra","ref_only",
                            "met_only","both","emitted")}
                        means={k:sum(r[k] for r in selected)/len(selected) for k in
                               ("atp","ahp","ca","threshold")}
                        voice.record(stage="physiology",seed=n,group=group,index=logged["index"],
                                     position=i,active=step["active"],start=ticks[0],ticks=len(ticks),
                                     best_gap=min((r["best_gap"] for r in selected if r["best_gap"] is not None),
                                                  default=None),
                                     cells_by_tick=selected if not step["active"] else None,
                                     **sums,**means)
            require(start==marker(core) and torch.equal(data["W"],core.spiking_language_loop.w_projector)
                    and voice.frozen(core)==data["frozen"],"Runtime drift")
    voice.record(stage="checked",seed=n,calibration="direct",observations=len(select(source,"free")))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    replay(Path(sys.argv[1]),int(sys.argv[2]))
