"""Structural fixture for observer only; zero actual organism/native ticks."""
import unittest
from types import SimpleNamespace
import torch
from .train_recovery_window import observe_training_recovery
class FixtureLife:
 def __init__(self):self.cfg=SimpleNamespace(language_full_window=True,ticks_per_token=4)
 def present(self,owner,x,**kw):
  frames=[]
  for i in range(4):
   owner.chemistry.tick+=1;event=int(kw.get('token_event_at_start',True)is False)
   frames.append(SimpleNamespace(tick_id=owner.chemistry.tick,mesh_final_source=torch.tensor([[0 if event else -1]],dtype=torch.long),mesh_activity=torch.tensor([[float(event)]]),spikes_by_zone=torch.tensor([[[float(event)]]])))
  return SimpleNamespace(zone_event_frames=frames)
class FixtureCore:
 def __init__(self):self.life=FixtureLife();self.chemistry=SimpleNamespace(tick=0)
 def _require_life(self):return self.life
 def _language_token_components(self,q_vec,prefix,pos,*,cortical_learning,mesh_recovery_extra_windows=0):
  a=self.life.present(self,q_vec,plastic_override=cortical_learning,token_event_at_start=True,dwell_refractory_continuation=False)
  frames=list(a.zone_event_frames);extra=0
  if mesh_recovery_extra_windows:
   b=self.life.present(self,q_vec,plastic_override=cortical_learning,token_event_at_start=False,dwell_refractory_continuation=False);frames+=b.zone_event_frames;extra+=1
  return None,SimpleNamespace(zone_event_frames=frames,dwell_telemetry=dict(recovery_extra_windows_used=extra,recovery_total_ticks=len(frames))),None,None
class Tests(unittest.TestCase):
 def test_norm_preserving_extra_only_and_restoration(self):
  q=torch.arange(64,dtype=torch.float32);c=FixtureCore();orig=FixtureCore._language_token_components;original_life=FixtureLife.present
  with observe_training_recovery(c,'sham')as rec:
   c._language_token_components(q,[],0,cortical_learning=True,mesh_recovery_extra_windows=1)
   c._language_token_components(q,[1],1,cortical_learning=True,mesh_recovery_extra_windows=1)
  self.assertIs(FixtureCore._language_token_components,orig);self.assertIs(FixtureLife.present,original_life)
  self.assertEqual(len(rec),2);self.assertEqual(rec[0]['actual_extra_windows'],1);self.assertEqual(rec[0]['actual_physical_ticks'],8);self.assertEqual(rec[1]['actual_extra_windows'],0)
  a,b=rec[0]['windows'];self.assertEqual(a['base_input_sha'],b['base_input_sha']);self.assertNotEqual(b['base_input_sha'],b['presented_input_sha']);self.assertAlmostEqual(b['input_norm'],b['presented_norm'],places=4)
 def test_stock_no_extra(self):
  c=FixtureCore()
  with observe_training_recovery(c,'full-stock')as r:c._language_token_components(torch.ones(64),[],0,cortical_learning=True,mesh_recovery_extra_windows=1)
  self.assertEqual(r[0]['actual_extra_windows'],0);self.assertEqual(r[0]['actual_physical_ticks'],4)
if __name__=='__main__':unittest.main()
