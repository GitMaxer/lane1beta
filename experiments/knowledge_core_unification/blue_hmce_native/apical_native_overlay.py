"""Optional passive native apical observer overlay for prospective runs only."""
import run_native as engine
import full_wave_physical as physical
import apical_witness as apical
ORIGINAL_PANEL=engine.panel

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,emit,guard,scope_enabled=True):
    if not scope_enabled:
        # Bare stock is truly observer-off; pinned runner compares exact
        # native receipts and restored owner against observed wrapper-on.
        return ORIGINAL_PANEL(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,emit,guard,scope_enabled=False)
    with apical.scope(core)as captured:
        def log(r):
            extra=list(captured);captured.clear()
            emit(dict(r,actual_apical=extra))
        out=ORIGINAL_PANEL(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,atlas,all_sources,log,guard,scope_enabled=scope_enabled)
    engine.req(not captured,'unjoined actual apical free receipts')
    return out

def train_wave(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard):
    start=int(core.chemistry.tick)
    with apical.scope(core)as captured:
        d=physical.train_wave(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard)
    end=int(core.chemistry.tick)
    engine.req(all(start<=r['tick']<=end for r in captured),'actual apical wave physical clock range')
    emit(dict(stage='hmce_apical_wave',wave=wave,mode=mode,start_tick=start,end_tick=end,actual_apical=captured,training=True))
    return d
