import copy,unittest
from dataclasses import replace
import numpy as np
from cell_atlas_v28 import CellAtlas,Cell
from expandable_property_chart_v25 import ExpandableChart
from run_cell_atlas_v28 import drift,run
from run_expandable_property_chart_v25 import panel
from run_bridge_lifecycle_v21 import registry
from bridge_lifecycle_v21 import CONTEXTS

class AtlasTest(unittest.TestCase):
 def test_transition_and_abstention(self):
  a=CellAtlas(ExpandableChart(registry()));q=np.zeros(64,dtype=np.float32)
  for w in range(6):
   t,h=drift(a.schema.registry,w);a.observe(t,w);x=a.diagnostic(h,q)['metrics']['kind:A_to_B']['adaptive']
   self.assertEqual((x['correct'],x['wrong'],x['n']),((0,0,16)if w==0 else (8,0,16)if w in (2,4) else (16,0,16)))
   if w==2:self.assertEqual(a.cells['kind','A_to_B',CONTEXTS[1],2].state,'SUSPENDED')
   if w==3:self.assertEqual(a.cells['kind','A_to_B',CONTEXTS[1],2].value,'wood')
   if w==5:self.assertEqual(a.cells['kind','A_to_B',CONTEXTS[1],2].value,'metal')
 def test_independent_schema_and_conflict(self):
  a=CellAtlas(ExpandableChart(registry()));q=np.zeros(64,dtype=np.float32)
  for w in range(6):
   t,h=panel(a.schema.registry,w);a.observe(t,w);d=a.diagnostic(h,q)
  k=d['metrics']['kind:A_to_B']['adaptive'];self.assertEqual((k['correct'],k['covered'],k['wrong'],k['n']),(16,16,0,32));self.assertEqual(d['metrics']['kind:B_to_A']['adaptive']['correct'],32);self.assertEqual(d['metrics']['texture:A_to_B']['adaptive']['correct'],32);self.assertEqual(a.cells['kind','A_to_B',CONTEXTS[0],2].state,'DROPPED')
 def test_atomic_bad_window_and_unknown(self):
  a=CellAtlas(ExpandableChart(registry()));t,h=panel(a.schema.registry,0);a.observe(t,0);old=a.snapshot()
  with self.assertRaises((ValueError,RuntimeError,AssertionError)):a.observe(h,1)
  self.assertEqual(a.snapshot(),old)
  self.assertIsNone(a._cell('kind','B_to_A',CONTEXTS[0],'unseen','adaptive',{}))
 def test_continuous_interpolation_no_guess(self):
  a=CellAtlas(ExpandableChart(registry()));a.cells['kind','A_to_B',CONTEXTS[0],2]=Cell('metal','ACTIVE');a.cells['kind','A_to_B',CONTEXTS[0],3]=Cell('metal','ACTIVE')
  # Stub measured mass only; no actual source/held claim.
  from types import SimpleNamespace
  m=SimpleNamespace(mass=2.5,situation=CONTEXTS[0]);self.assertEqual(a._predict(m,'kind','A_to_B','adaptive',{}),'metal')
  a.cells['kind','A_to_B',CONTEXTS[0],3]=Cell('wood','ACTIVE');self.assertIsNone(a._predict(m,'kind','A_to_B','adaptive',{}))
 def test_no_held_update_and_fresh_conflict_is_real_error(self):
  a=CellAtlas(ExpandableChart(registry()));q=np.zeros(64,dtype=np.float32)
  for w in range(2):
   t,h=drift(a.schema.registry,w);a.observe(t,w)
  before=a.snapshot();d=a.diagnostic(h,q);self.assertEqual(before,a.snapshot());self.assertEqual(d['metrics']['kind:A_to_B']['adaptive']['correct'],16)
  m=a.schema._windows[1][0];bad=replace(m,mass=8 if m.mass==2 else 2);self.assertNotEqual(a._predict(bad,'kind','A_to_B','adaptive',{}),dict(m.labels)['kind'])
if __name__=='__main__':unittest.main()
