"""Mechanical fixture for exact existing native _present_language_window method.
No trained owner, token target, or production mutation. Run with native repo on PYTHONPATH.
"""
import unittest
from types import SimpleNamespace as S
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from audit import Boundary, request_retry, Authority
class Native(unittest.TestCase):
    def make(self,events,phase='awake'):
        calls=[]
        def present(core,x,**kw):
            calls.append(kw);mask=events[len(calls)-1]
            return S(zone_event_frames=(S(mesh_activity=torch.ones(1),mask=mask),),
                     spike_count_window=torch.zeros((1,1)),dwell_telemetry={})
        life=S(cfg=S(language_full_window=True,ticks_per_token=1),present=present)
        core=S(_require_life=lambda:life,chemistry=S(phase=phase),spiking_language_loop=S(stop_on_zonal_event=True,
                _final_zonal_source_mask=lambda f:None if f.mask is None else torch.tensor([f.mask])))
        return core,calls
    def run_window(self,events,cap=1,phase='awake'):
        core,calls=self.make(events,phase)
        result=Flat._present_language_window(core,torch.zeros(1),concepts=[],cortical_learning=False,
            hippocampal_learning=False,dwell_value_signal=0,min_dwell=1,extra_windows=cap)
        return calls,result.dwell_telemetry
    def test_existing_retry_has_no_second_onset(self):
        calls,r=self.run_window([False,True]);self.assertEqual([x['token_event_at_start']for x in calls],[True,False])
        self.assertEqual(r['recovery_extra_windows_used'],1)
        self.assertEqual([x['final_zonal_event']for x in r['recovery_windows']],[False,True])
    def test_native_first_event_no_recovery(self):
        calls,r=self.run_window([True]);self.assertEqual(len(calls),1);self.assertEqual(r['recovery_extra_windows_used'],0)
    def test_native_silent_at_cap(self):
        calls,r=self.run_window([False,False]);self.assertEqual(len(calls),2);self.assertEqual(r['recovery_extra_windows_used'],1)
        self.assertFalse(r['recovery_windows'][-1]['final_zonal_event'])
    def test_native_absent_mask_or_nonawake_break(self):
        for events,phase in (([None],'awake'),([False],'sleep')):
            calls,r=self.run_window(events,phase=phase);self.assertEqual(len(calls),1)
    def test_boundary_cap_rejects_reuse(self):
        a=Authority('CURRENT','CURRENT','QUALIFIED','OBSERVED',True)
        b=Boundary(1,True,True,False,True,1,1)
        self.assertEqual(request_retry(b,lambda:a),'CAP_EXHAUSTED')
if __name__=='__main__':unittest.main()
