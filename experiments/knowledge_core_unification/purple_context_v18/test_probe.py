import contextlib
import unittest
from types import SimpleNamespace as NS
from probe import positive_first_only,observe
@contextlib.contextmanager
def hook(obj,name,fn):
    before=getattr(obj,name);setattr(obj,name,fn)
    try:yield
    finally:setattr(obj,name,before)
class Mask:
    def __init__(self,event):self.event=event
    def any(self):return self.event
class Fake:
    def __init__(self,full=True,event=False):
        self.chemistry=NS(tick=0);self.calls=[]
        self.life=NS(cfg=NS(language_full_window=full,ticks_per_token=4),present=self.present)
        self.spiking_language_loop=NS(stop_on_zonal_event=True,_final_zonal_source_mask=lambda f:Mask(f.event))
        self.event=event
    def _require_life(self):return self.life
    def present(self,core,x,**kw):
        self.calls.append(kw);frames=[]
        for _ in range(4):
            self.chemistry.tick+=1;frames.append(NS(tick_id=self.chemistry.tick,mesh_activity=1,router_input=1,spikes_by_zone=0,event=self.event))
        self.last=NS(zone_event_frames=frames,dwell_telemetry={"actual_ticks":4})
        return self.last
    def _present_language_window(self,x,**kw):
        return self.life.present(self,x,token_event_at_start=True,dwell_refractory_continuation=False)
def kwargs(**overrides):
    return dict(concepts=["test"],cortical_learning=False,hippocampal_learning=False,
                dwell_value_signal=.2,min_dwell=2,extra_windows=1)|overrides
class TestProbe(unittest.TestCase):
    def test_exact_first_policy(self):
        c=Fake();out=positive_first_only(c,None,**kwargs())
        self.assertEqual(c.calls,[dict(concepts=["test"],plastic_override=False,
            hippocampal_learning_override=False,dwell_value_signal=.2,dwell_min_ticks=4,
            stop_on_zonal_event=True,token_event_at_start=True,dwell_refractory_continuation=False)])
        self.assertEqual(out.dwell_telemetry["recovery_extra_windows_used"],0)
        self.assertIs(out.zone_event_frames,c.last.zone_event_frames)
        self.assertNotIn("recovery_windows",c.last.dwell_telemetry)
    def test_single_eventful(self):
        c=Fake(event=True);out=positive_first_only(c,None,**kwargs())
        self.assertTrue(out.dwell_telemetry["recovery_windows"][0]["final_zonal_event"])
    def test_nonfull_policy(self):
        c=Fake(full=False);positive_first_only(c,None,**kwargs())
        self.assertNotIn("stop_on_zonal_event",c.calls[0]);self.assertEqual(c.calls[0]["dwell_min_ticks"],2)
    def test_refuse_training_or_noncap1(self):
        for kw in (kwargs(cortical_learning=True),kwargs(extra_windows=0),kwargs(extra_windows=2)):
            with self.assertRaises(ValueError):positive_first_only(Fake(),None,**kw)
    def test_independent_observer_and_restore_hooks(self):
        c=Fake();old=c.life.present
        with observe(c,"first_only",hook,repr)as (g,physical):c._present_language_window(None,**kwargs())
        self.assertEqual(len(g),1);self.assertEqual(len(physical),4);self.assertEqual(g[0][0]["ticks"],4)
        self.assertEqual(c.life.present,old)
if __name__=="__main__":unittest.main()
