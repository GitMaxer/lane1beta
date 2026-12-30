"""Read-only actual free physiology capture around the pinned native panel.

Each normal panel source is evaluated through the same engine, with extra
passive life.tick observation only inside the disposable owner. Captured raw
chemistry/column bytes are joined to actual physical frames by source+tick.
"""
from __future__ import annotations
import contextlib,functools
import run_native as engine
from physiology_witness import capture,step_trace
from fresh_source_alias_capture import tensor
ORIGINAL_PANEL=engine.panel

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,emit,guard,scope_enabled=True):
    out={};life=core._require_life()
    # One row at a time lets the pinned panel own the exact evaluation
    # transaction. Additional observer is callable (not exported runtime data).
    for row in rows:
        extra=[]
        orig=life.tick
        @functools.wraps(orig)
        def tick(owner,x,*a,**kw):
            before=int(core.chemistry.tick);engine.req(owner is core,"foreign physical owner")
            with step_trace(core)as steps:result=orig(owner,x,*a,**kw)
            end=int(core.chemistry.tick);fs=tuple(result.zone_event_frames)
            engine.req(end==before+1 and len(fs)==1 and fs[0].tick_id==end,"actual physical frame")
            z=fs[0]
            extra.append(dict(tick=end,before=before,active=list(z.active_zone_ids),spikes=tensor(z.spikes_by_zone),final=tensor(z.mesh_final_source),**capture(core,z,steps)))
            return result
        def log(r):
            phys=[x for x in r["events"]if x["stage"]=="physical"]
            engine.req(len(phys)==len(extra) and all(all(x[k]==y[k]for k in("tick","before","active","spikes","final"))for x,y in zip(phys,extra)),"independent free physiology frame join")
            r=dict(r,actual_free_physiology=extra);emit(r)
        with engine.ar.hook(life,"tick",tick):
            got=ORIGINAL_PANEL(core,[row],ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,log,guard,scope_enabled=scope_enabled)
        out.update(got)
    return out
