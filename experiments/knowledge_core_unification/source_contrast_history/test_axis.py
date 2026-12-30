"""Detached source-axis admission/math and target-leakage controls."""
import copy,json,unittest
import numpy as np
from absent_answer_axis_audit import difference,evaluate_axis,fit_axis,geometry_only,geom,load
class SourceAxisTests(unittest.TestCase):
 def test_zero_and_source_swap(self):
  def r(x):return dict(raw_query=np.asarray(x,float))
  a,b=r([1,0]),r([0,1])
  self.assertIsNone(fit_axis([(a,a)],"raw_query"))
  f=fit_axis([(a,b)],"raw_query");z=fit_axis([(a,b)],"raw_query",[-1])
  self.assertTrue(evaluate_axis(f,(a,b),"raw_query")["ordered"])
  self.assertFalse(evaluate_axis(z,(a,b),"raw_query")["ordered"])
  self.assertFalse(evaluate_axis(f,(a,a),"raw_query")["available"])
 def test_geometry_scrubs_lexical_and_outcome_fields(self):
  r=dict(source={"key":("scope","giver","person","Mia"),"context":"north archive","split":"train","wrapper":0,"role":"giver"},sid="s",mode="context",tag="x",raw_query=np.ones(64),expected=12,actual={"decision_ids":[11]},steps=[dict(pos=0,eventful=True,features={"read":np.ones(516)},target=12,winner=11,score=np.arange(50257))])
  p=geometry_only([r])[0]
  self.assertEqual(set(p),{"source","sid","mode","tag","raw_query","steps"})
  self.assertEqual(set(p["steps"][0]),{"pos","eventful","features"})
def actual_counterfactual(name,path):
 rows,_=load(name,path)
 before=json.dumps(geom(rows,name),sort_keys=True,separators=(",",":"),allow_nan=False)
 for i,r in enumerate(rows):
  r["expected"]=(r["expected"]+100+i)%50256;r["actual"]={"deliberately_wrong_diagnostic":True}
  for s in r["steps"]:
   if s["eventful"]:
    s["target"]=None;s["winner"]=0;s["score"]=np.zeros(50257,dtype=np.float32)
 after=json.dumps(geom(rows,name),sort_keys=True,separators=(",",":"),allow_nan=False)
 assert before==after,"target/output fields leaked into source geometry"
 return len(rows)
