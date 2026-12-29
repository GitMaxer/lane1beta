import unittest,numpy as np
from chart_bridge import *
from knowledge_core import Evidence
from scoped_charts import ScopedCharts

class Tests(unittest.TestCase):
 def test_source_leakage_and_revoked_witness(self):
  m=Measurements()
  for c,stage in enumerate(("fit","val","cal")):
   for j in range(2):m.add(Measurement(c,0,0,1.0,f"{c}-{j}","same-group" if j==0 else f"g{c}",stage))
  with self.assertRaises(ValueError):m.dataset({0,1,2})
  m=Measurements()
  for j in range(2):m.add(Measurement(0,0,0,1.0,f"e{j}",f"g{j}","fit"))
  m.revoke("e0");m.revoke("e0")
  # Historical duplicate cannot revive.
  m.add(Measurement(0,0,0,1.0,"e0","g0","fit"))
  with self.assertRaises(ValueError):m.dataset({0})
 def test_unobserved_category_and_native_authority(self):
  k=KnowledgeCore();r=np.random.default_rng(42)
  for v in ("subject","cat","partner"):k.add_anchor(v,r.normal(size=64))
  bs=tuple(zip(k.roles,("subject","partner","cat")))
  for j in range(2):k.observe(Evidence("scope",f"e{j}","o",f"w{j}",f"g{j}",-1,"append",bs))
  c=Cue("agent","subject",(("q0","qa"),("q1","qb")),"q")
  for e,g in c.witnesses:k.observe_cue("scope","q","agent","subject",e,g)
  b=ChartBridge(k,{"scope":0},{"cat":0},{"partner":0},Measurements(),[0])
  self.assertEqual(b.predict("scope",(c,),"object","partner")["status"],"UNKNOWN")
