"""Read-only, exact native training tick observer; use with runner wrapper only."""
from __future__ import annotations
import collections,contextlib,functools
import numpy as np
import run_native as engine
from fresh_source_alias_capture import tensor

ORIGINAL_TRAIN=engine.train_wave
PHYS_WITNESS=False

def train_wave(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard):
    life=core._require_life()
    start=int(core.chemistry.tick)
    state=dict(lesson=-1,phase="other",position=None,prefix=None)
    counts=collections.Counter();spikes=collections.Counter();frames=[]
    def prepare(original):
        @functools.wraps(original)
        def f(prompt,q_raw,*a,**kw):
            state["lesson"]+=1
            engine.req(state["lesson"]<len(rows)and rows[state["lesson"]]["prompt"]==prompt,"full-wave native source order")
            engine.req(state["phase"]=="other","overlapping actual query/teacher phase")
            state.update(phase="PREP",position=None,prefix=None)
            try:return original(prompt,q_raw,*a,**kw)
            finally:state["phase"]="other"
        return f
    def components(original):
        @functools.wraps(original)
        def f(q,prefix,pos,*a,**kw):
            i=state["lesson"]
            engine.req(0<=i<len(rows)and pos in (0,1)and state["phase"]=="other","full-wave actual teacher position")
            engine.req(list(prefix)==list(rows[i]["response_ids"][:pos]),"actual native teacher prefix")
            state.update(phase="ONSET"if pos==0 else"STOP",position=pos,prefix=list(prefix))
            try:return original(q,prefix,pos,*a,**kw)
            finally:state.update(phase="other",position=None,prefix=None)
        return f
    def tick(original):
        @functools.wraps(original)
        def f(owner,x,*a,**kw):
            before=int(core.chemistry.tick)
            engine.req(owner is core,"foreign physical owner")
            inp=tensor(x)
            if PHYS_WITNESS:
                from physiology_witness import step_trace
                with step_trace(core)as steps:out=original(owner,x,*a,**kw)
            else:out=original(owner,x,*a,**kw);steps=None
            end=int(core.chemistry.tick)
            fs=tuple(out.zone_event_frames)
            engine.req(end==before+1 and len(fs)==1 and fs[0].tick_id==end,"actual tick/frame mismatch")
            z=fs[0];phase=state["phase"];i=state["lesson"]
            proxy=0. if z.spikes_by_zone is None else float(np.abs(z.spikes_by_zone.detach().cpu().contiguous().numpy()).sum())
            counts[phase]+=1;spikes[phase]+=proxy;frames.append(end)
            if PHYS_WITNESS:
                from physiology_witness import capture
                physiology=capture(core,z,steps)
            else:physiology=None
            emit(dict(stage="hmce_train_physical",wave=wave,mode=mode,lesson=i,key=rows[i]["key"]if 0<=i<len(rows)else None,physiology=physiology,
                 phase=phase,position=state["position"],prefix=state["prefix"],before=before,tick=end,input=inp,active=list(z.active_zone_ids),
                 weights=tensor(z.zone_weights),spikes=tensor(z.spikes_by_zone),mesh=tensor(z.mesh_activity),winner=tensor(z.mesh_winner_zones),
                 final=tensor(z.mesh_final_source),router=tensor(z.router_input)))
            return out
        return f
    with contextlib.ExitStack()as stack:
        for obj,name,wrap in ((core,"_prepare_language_query",prepare),(core,"_language_token_components",components),(life,"tick",tick)):
            stack.enter_context(engine.ar.hook(obj,name,wrap(getattr(obj,name))))
        dose=ORIGINAL_TRAIN(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard)
    end=int(core.chemistry.tick)
    engine.req(state["lesson"]==len(rows)-1 and frames==list(range(start+1,end+1))and len(frames)==dose["physical_ticks"],"full actual training frame accounting")
    emit(dict(stage="hmce_train_physical_summary",wave=wave,mode=mode,physical_ticks=len(frames),start_tick=start,end_tick=end,
              phase_counts=dict(counts),phase_spike_proxy=dict(spikes),spike_count_proxy=sum(spikes.values()),energy_measurement=False))
    return dose
