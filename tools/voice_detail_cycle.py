"""Physiology of speech in a frozen compact organism. Branches share a tired parent."""
import sys
from pathlib import Path
from unittest.mock import patch
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def state(core):
    c=core.chemistry
    columns=core.moe_cortex.columns
    return dict(tick=int(c.tick),clock=int(core.moe_cortex.global_clock_tick),phase=c.phase,
                chemicals={k:float(getattr(c.s,k)) for k in ("ach","ne","da","da_phasic","ht","ado","ox")},
                zone_atp=c.zone_atp.tolist(),pressure=float(c.process_s),
                down=[int(col.pyr.down_phase_mask.sum()) for col in columns],
                atp=[float(col.pyr.energy.mean()) for col in columns],
                replay=len(core.life.replay))


def pause(core,arm,ticks):
    import torch
    c=core.chemistry
    start=state(core)
    require(c.is_awake and not core.learning_enabled and not core.life.learning_enabled,
            "Pause needs a frozen waking parent")
    if arm=="sleep":
        c.request_sleep()
    counts=Counter()
    zero=torch.zeros(core.life.n_input)
    for i in range(ticks):
        phase=c.phase
        counts[phase]+=1
        core.life.tick(core,zero)
        require(int(c.tick)==start["tick"]+i+1 and
                int(core.moe_cortex.global_clock_tick)==int(c.tick),"Clock divergence")
        if phase!=c.phase or (i+1)%500==0 or i==0:
            voice.record(stage="phase",arm=arm,elapsed=i+1,source=phase,state=state(core))
        if arm=="sleep" and c.is_awake:
            break
        if arm=="quiet":
            require(c.is_awake,"Wake control entered sleep")
    completed=c.is_awake
    voice.record(stage="interval",arm=arm,duration=sum(counts.values()),phases=dict(counts),
                 completed=completed,before=start,after=state(core))
    return sum(counts.values()),completed


def stream(core,cfg,rows,arm):
    from ziwago.cortex import column
    original=column.afferent_gain
    contacts=[]
    def received(ach,snr_boost):
        control=original(ach,snr_boost,nicotinic=False)
        applied=control if arm=="no_nicotinic" else original(ach,snr_boost)
        contacts.append((ach,control,applied))
        return applied
    with patch.object(column,"afferent_gain",received):
        for row in rows:
            contacts.clear()
            before=state(core)
            result,steps=rollout(core,cfg,row["prompt"],10)
            require(len(contacts)>0,"Missing ACh receiver")
            if arm in ("prefix","uninterrupted"):
                require(all(result[k]==row[k] for k in ("ids","ticks","spikes","winners","finish"))
                        and all(s["raster"]==r["raster"] and s["scores"]==r["scores"]
                                for s,r in zip(steps,row["detail"],strict=True)),"Replay drift")
            voice.record(stage="free",arm=arm,index=row["index"],expected=row["expected"],
                         gold=row["gold"],exact=result["ids"]==row["gold"],before=before,
                         after=state(core),contact_count=len(contacts),contact_first=contacts[0],
                         gain_avg=sum(t[2] for t in contacts)/len(contacts),
                         raster=[s["raster"] for s in steps],**result)


def run(d,n):
    import torch
    import numpy as np
    np.random.seed(n)
    data=read(d,"direct",n)
    cfg=data["cfg"]
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    start=marker(core)
    rows=select(load(d,f"direct{n}"),"free",group="forward_0")
    require(len(rows)==32,"Expected complete forward series")
    duration=core.life.cfg.max_sleep_ticks
    voice.record(stage="spec",seed=n,cfg=cfg,W=voice.fingerprint(data["W"]),
                 max_ticks=duration,split=16,external_sleep=callable(getattr(core,"external_sleep_phase_fn",None)))
    with core.evaluation_context():
        stream(core,cfg,rows[:16],"prefix")
        parent=marker(core),state(core)
        for arm in ("uninterrupted","no_nicotinic","sleep","quiet"):
            with core.evaluation_context():
                require((marker(core),state(core))==parent,"Unmatched fatigue")
                voice.record(stage="branch",arm=arm,parent=parent[0],state=parent[1])
                ready=True
                if arm in ("sleep","quiet"):
                    duration,ready=pause(core,arm,duration)
                if ready:
                    stream(core,cfg,rows[16:],arm)
            require((marker(core),state(core))==parent,"Pause rollback failed")
    require(marker(core)==start and voice.frozen(core)==data["frozen"]
            and torch.equal(core.spiking_language_loop.w_projector,data["W"])
            and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Unexpected drift")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
