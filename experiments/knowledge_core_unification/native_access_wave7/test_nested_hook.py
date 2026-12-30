"""Exercise actual evaluate entry point with nested observer hook, no native owner."""
import contextlib,importlib.util
from pathlib import Path
from types import SimpleNamespace as S
import pytest
ROOT=Path(__file__).parent

def load(name):
    p=ROOT/f'{name}.py';s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@contextlib.contextmanager
def hook(obj,key,value):
    exists=key in vars(obj);old=vars(obj).get(key);setattr(obj,key,value)
    try:yield
    finally:
        if exists:setattr(obj,key,old)
        else:delattr(obj,key)

def exercise(mod,monkeypatch):
    core=S(chemistry=S(tick=0));life=S();core.life=life;underlying=[];independent=[]
    def tick(owner,*a,**kw):
        assert owner is core;core.chemistry.tick+=1;underlying.append(core.chemistry.tick);return S(zone_event_frames=(S(tick_id=core.chemistry.tick),))
    life.tick=tick
    def lang(*a,**kw):
        frames=[]
        for _ in range(4):frames.extend(life.tick(core).zone_event_frames)
        return S(zone_event_frames=frames)
    core._present_language_window=lang
    def gen(*a,**kw):return core._present_language_window(cortical_learning=False,extra_windows=0)
    core.pure_neural_generate_response=gen
    def assay(c,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,*a):
        original=life.tick
        def independent_hook(owner,*a,**kw):
            r=original(owner,*a,**kw);independent.append(core.chemistry.tick);return r
        # Like P19 cap.observe_source, installs inside evaluate's outer hooks.
        with hook(life,'tick',independent_hook):core.pure_neural_generate_response()
        if independent!=[1,2,3,4]:raise RuntimeError('actual whole call native ticks')
        return [dict(ranks=[{}])]
    p46=S(p19=S(ar=S(hook=hook),assay=assay),evidence_state=lambda *_:('QUALIFIED','OBSERVED'))
    monkeypatch.setattr(mod,'count_frame',lambda frame,owner,clock:(0,0,(0,)))
    try:
        result,ledger=mod.evaluate(p46,core,None,[{}],None,None,None,None,None,None,'stock',lambda:None,{},'stock')
    finally:assert life.tick is tick and core._present_language_window is lang and core.pure_neural_generate_response is gen
    assert underlying==independent==[1,2,3,4] and [z['tick']for z in ledger[0][0]['ticks']]==[1,2,3,4]

def test_original_stale_outer_capture_reproduces_failure(monkeypatch):
    with pytest.raises(RuntimeError,match='actual whole call native ticks'):exercise(load('run_rss1100'),monkeypatch)

def test_correct_current_tick_chain_preserves_both_observers(monkeypatch):exercise(load('run_rss1100_observer'),monkeypatch)
