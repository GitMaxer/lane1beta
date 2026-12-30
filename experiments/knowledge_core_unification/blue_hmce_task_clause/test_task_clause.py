import unittest,torch
from task_clause import Scope,pair
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
class RO:
 def __init__(self,core):self.core=core;self.last_top_pole_idx=-1
 def clean_up_stimulus_in_ca3_attractor(self,q):self.last_top_pole_idx=0 if q is self.core.a else 1;return q,[(1.,q)]
class Core:
 _decoder_query=staticmethod(Flat._decoder_query)
 def __init__(self):self.a=torch.nn.functional.one_hot(torch.tensor(0),64).float();self.b=torch.nn.functional.one_hot(torch.tensor(1),64).float();self.dendritic_plateau_readout=RO(self);self.prep=[]
 def encode_text(self,text):return [1]if text.startswith('For ')else[2]
 def clause_content_ids(self,ids):return list(ids)
 def compute_clause_attractor_poles(self,prompt):
  self.clause_content_ids([1]);a,_=self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(self.a);self.clause_content_ids([2]);b,_=self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(self.b);return [a,b]
 def _prepare_language_query(self,prompt,q):
  p=self.compute_clause_attractor_poles(prompt);self.prep.extend([*p,p[-1].roll(1)]);return p[0],p,None
class Tests(unittest.TestCase):
 def test_actual_clause_roles_and_same_prep(self):
  raw=b'For Clara ref R00, state the badge color.';a=[];results={};preps={}
  for mode in ('stock','content','sham'):
   c=Core();log=[]
   with Scope(c,raw,mode,log.append).scope():q,p,_=c._prepare_language_query(raw.decode(),c.a);results[mode]=c._decoder_query(q,p);preps[mode]=torch.stack(c.prep);self.assertEqual(sum(r['stage']=='actual_clause_pole'for r in log),2)
  self.assertTrue(torch.equal(preps['stock'],preps['content']));self.assertTrue(torch.equal(preps['stock'],preps['sham']));self.assertTrue(torch.allclose(results['content'],Core().a,rtol=0,atol=2e-6));self.assertGreater(float(torch.linalg.norm(results['content']-results['stock'])),.1);self.assertAlmostEqual(float(results['stock']@results['content']),float(results['stock']@results['sham']),places=6)
 def test_true_two_event_and_unknown_stock(self):
  c=Core();raw=b'Alice sent a parcel to Bob, Bob sent another parcel to Mary.';logs=[]
  with Scope(c,raw,'content',logs.append).scope():q,p,_=c._prepare_language_query(raw.decode(),c.a);z=c._decoder_query(q,p);self.assertTrue(torch.equal(z,Flat._decoder_query(q,p)))
  self.assertFalse(any(r['stage']=='decoder_task_clause'for r in logs))
 def test_identical_poles_and_ambiguous_refuse(self):
  q=Core().a;z,r=pair(q,q,'content');self.assertTrue(torch.equal(z,q));self.assertIsNone(r)
if __name__=='__main__':unittest.main(verbosity=2)
