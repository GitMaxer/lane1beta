"""P18 detached bounded native recovery observer and first-only control."""
import contextlib,copy

def positive_first_only(core,x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
    if extra_windows!=1 or cortical_learning is not False:
        raise ValueError("first-only control requires cap1 and frozen cortex")
    life=core._require_life()
    full=life.cfg.language_full_window
    options=dict(concepts=concepts,plastic_override=cortical_learning,
                 hippocampal_learning_override=hippocampal_learning,
                 dwell_value_signal=dwell_value_signal,
                 dwell_min_ticks=int(life.cfg.ticks_per_token) if full else min_dwell)
    if full and getattr(core.spiking_language_loop,"stop_on_zonal_event",False):
        options["stop_on_zonal_event"]=True
    # Native recovery_window(attempt=0) is a nullcontext. No delivery intervention.
    result=life.present(core,x,**options,token_event_at_start=True,dwell_refractory_continuation=False)
    frames=tuple(result.zone_event_frames)
    event=any(bool(core.spiking_language_loop._final_zonal_source_mask(f).any())
              for f in frames if getattr(f,"mesh_activity",None) is not None)
    out=copy.copy(result)
    out.dwell_telemetry=dict(result.dwell_telemetry or {},
        recovery_windows=[dict(window=0,actual_ticks=len(frames),final_zonal_event=event)],
        recovery_extra_windows_used=0,recovery_total_ticks=len(frames))
    return out

@contextlib.contextmanager
def observe(core,mode,hook,sha):
    """Only records independent actual present boundaries, never alters frames."""
    if mode not in ("stock","first_only","cap1"):raise ValueError(mode)
    life=core._require_life(); present=life.present; window=core._present_language_window
    groups=[]; physical=[]; current=None
    def observed(*args,**kw):
        assert current is not None
        before=int(core.chemistry.tick)
        out=present(*args,**kw)
        after=int(core.chemistry.tick)
        frames=tuple(out.zone_event_frames)
        assert [int(f.tick_id) for f in frames]==list(range(before+1,after+1))
        assert frames
        event=any(bool(core.spiking_language_loop._final_zonal_source_mask(f).any())
                  for f in frames if getattr(f,"mesh_activity",None) is not None)
        hashes=[sha((f.router_input,f.mesh_activity,f.spikes_by_zone)) for f in frames]
        record=dict(ticks=after-before,frames=hashes,event=event,
                onset=kw.get("token_event_at_start",True),
                stop=kw.get("stop_on_zonal_event",False),
                refractory=kw.get("dwell_refractory_continuation",None))
        current.append(record);physical.extend(hashes)
        return out
    def grouped(x,**kw):
        nonlocal current
        assert current is None
        assert kw["extra_windows"]==(0 if mode=="stock" else 1)
        current=[];groups.append(current)
        try:
            if mode=="first_only":return positive_first_only(core,x,**kw)
            return window(x,**kw)
        finally:current=None
    with hook(life,"present",observed),hook(core,"_present_language_window",grouped):
        yield groups,physical
    assert all(1<=len(g)<=(2 if mode=="cap1" else 1) for g in groups)
    assert all(g[0]["onset"] and all(not w["onset"] for w in g[1:]) for g in groups)
    assert all(not w["event"] for g in groups for w in g[:-1])
