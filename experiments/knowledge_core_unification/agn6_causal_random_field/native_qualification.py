"""Bounded independent *physical* histories, exact owner/clock rollback.

No new readout, target token, threshold or weights. Ordinary integrated
present_fast calls on fresh stochastic PYR owners; portable is opt-in. The
split scope resumes from the serialized immutable policy halfway through an
uninterrupted physical history (not a persistent whole-organism restart).
"""
from __future__ import annotations
import argparse, contextlib, json, statistics, tempfile, time
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_scope import scoped,sha
from ziwago.core import neuron as neuron_module
from random_field import Field

MODES=("plain","observe","portable_bg","portable_both","portable_restart")

def run(seed,root,columns,neurons,device,ticks):
    if ticks<4 or ticks%2:raise ValueError("even ticks >=4")
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    src=ExpandedSource(q,seed)
    keys=[FIT[i%len(FIT)] if i<ticks//2 else HELD[i%len(HELD)] for i in range(ticks)]
    cues=[src.sensory(k).detach().cpu().contiguous().clone() for k in keys]
    q.to(device)
    field=Field(seed)
    w=_native_sha(q); mw=mesh_weights(q); initial=_checkpoint(q)
    result={}
    original=(torch.bernoulli,neuron_module.randn_like)
    try:
        for mode in MODES:
            rows=[]
            split=mode=="portable_restart"
            chunks=[range(0,ticks//2),range(ticks//2,ticks)] if split else [range(ticks)]
            with q.evaluation_context(strict_content=True):
                for part in chunks:
                    restored=Field.from_state(json.loads(json.dumps(field.state()))) if split else field
                    scope=contextlib.nullcontext({}) if mode=="plain" else scoped(
                        q,restored,"portable_both" if split else mode)
                    with scope as receipt:
                        for i in part:
                            c=cues[i].to(device)
                            bef=int(q.chemistry.tick)
                            if device=="cuda":torch.cuda.synchronize()
                            start=time.perf_counter_ns()
                            out=q.life.present_fast(q,c,hippocampal_learning_override=False)
                            if device=="cuda":torch.cuda.synchronize()
                            elapsed=time.perf_counter_ns()-start
                            frames=tuple(out.zone_event_frames)
                            if len(frames)!=1 or int(q.chemistry.tick)!=bef+1 or int(q.moe_cortex.global_clock_tick)!=bef+1 or int(frames[0].tick_id)!=bef+1:
                                raise RuntimeError("physical clock ABI")
                            if any(col.pyr.v_s.device.type!=device for col in q.moe_cortex.columns):
                                raise RuntimeError("physical device drift")
                            f=frames[0]
                            zones=list(map(int,out.active_expert_ids))
                            if not zones:raise RuntimeError("no zones")
                            observed=[]
                            for z in zones:
                                if mode=="plain":continue
                                r=receipt.get((bef+1,z))
                                if r is None or "background_mask" not in r or "ou_innovation" not in r:
                                    raise RuntimeError(f"exact active-zone random callsite missing: {(bef+1,z)}")
                                col=q.moe_cortex.columns[z]
                                if not col.pyr.cfg.stochastic:
                                    raise RuntimeError("OU not enabled")
                                observed.append(dict(zone=z,**r,applied_ou_state=sha(col.pyr.noise)))
                            if mode!="plain" and {z for t,z in receipt if t==bef+1}!=set(zones):
                                raise RuntimeError("unexpected physical draw scope")
                            rows.append(dict(tick=bef+1,cue=sha(c),route=zones,spikes=sha(f.spikes_by_zone),
                                             count=int(f.spikes_by_zone.count_nonzero().item()),
                                             mesh=sha(f.mesh_activity),final=sha(f.mesh_final_source),
                                             draws=observed,physical_ns=elapsed))
                    # New separate scope uses same clock address field, without rewinding the organism.
                if _native_sha(q)!=w or mesh_weights(q)!=mw:
                    raise RuntimeError("native weights changed")
            if (torch.bernoulli,neuron_module.randn_like)!=original:
                raise RuntimeError("scope leaked global callsites")
            if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:
                raise RuntimeError("physical rollback failed")
            result[mode]=rows
            print(seed,device,mode,len(rows),"ticks",flush=True)
        def cmp(a,b):
            x=result[a];y=result[b]
            keys=("tick","cue","route","spikes","count","mesh","final")
            return {k:sum(r[k]==s[k] for r,s in zip(x,y,strict=True)) for k in keys}
        stock=cmp("plain","observe")
        restart=cmp("portable_both","portable_restart")
        if any(v!=ticks for v in stock.values()):raise RuntimeError("native observational parity failed")
        if any(v!=ticks for v in restart.values()):raise RuntimeError("portable scope resume parity failed")
        draw_parity=sum(x["draws"]==y["draws"] for x,y in zip(result["portable_both"],result["portable_restart"],strict=True))
        if draw_parity!=ticks:raise RuntimeError("portable draw resume parity failed")
        maps={m:{(x["tick"],r["zone"]):r for x in result[m] for r in x["draws"]} for m in MODES[1:]}
        common=set(maps["portable_bg"])&set(maps["portable_both"])
        matches=sum(maps["portable_bg"][k]["background_uniform"]==maps["portable_both"][k]["background_uniform"] for k in common)
        if matches!=len(common):raise RuntimeError("independent stream changed")
        if not common:raise RuntimeError("no common background draws")
        def summarize(m):
            draws=list(maps.get(m,{}).values())
            return dict(ticks=len(result[m]),slots=len(draws),
                        spike_total=sum(r["count"] for r in result[m]),
                        background_events=sum(r["background_count"] for r in draws),
                        background_expected=sum(r["background_rate_sum"] for r in draws),
                        ou_n=sum(r["ou_n"] for r in draws),
                        ou_sum=sum(r["ou_sum"] for r in draws),
                        ou_square_sum=sum(r["ou_square_sum"] for r in draws),
                        median_instrumented_ns=statistics.median(r["physical_ns"] for r in result[m]))
        return dict(seed=seed,device=device,columns=columns,neurons=neurons,
                    actual_ticks=len(MODES)*ticks,stochastic=True,torch_version=torch.__version__,
                    field=field.state(),source_sha=src.table_sha,cue_sha=src.cue_sha,
                    native_weight_sha=w,mesh_weight_sha=list(mw),
                    stock_parity=stock,resumed_parity=restart,
                    resumed_draw_parity=draw_parity,background_common_slots=len(common),
                    independent_background_exact=matches,
                    portable_vs_native=cmp("observe","portable_both"),
                    arms={m:summarize(m) for m in MODES},
                    rollback_verified=len(MODES),rows=result)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--columns",type=int,default=4)
    p.add_argument("--neurons",type=int,default=64)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--ticks",type=int,default=16)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("real CUDA required")
    with tempfile.TemporaryDirectory() as td:
        r=run(a.seed,Path(td),a.columns,a.neurons,a.device,a.ticks)
        a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
        print(json.dumps({k:v for k,v in r.items() if k!="rows"},allow_nan=False),flush=True)
