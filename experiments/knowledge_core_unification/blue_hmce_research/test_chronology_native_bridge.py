import json,unittest,types
from pathlib import Path
import numpy as np,torch
from chronology_native_bridge import ChronologyScope,protected
from chronology_transition import PoleBridge,bounded_cue,Observation,qualify_and_fit,observation_from_receipts,paired_physical_audit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
PACKET=json.loads(Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());SOURCE=PACKET['rows'][0]

class MockRO:
 def __init__(self):self.w_ca3_attractors=torch.eye(64)[:3].clone();self.last_top_pole_idx=-1
 def _compute_cortical_sdr2048(self,ids,normalize=False):return torch.tensor([float(sum(ids)%1000)]+[0.]*2047)
 def clean_up_stimulus_in_ca3_attractor(self,q,q_sdr2048,recent_poles):
  self.last_top_pole_idx=int(q.argmax());v=self.w_ca3_attractors[self.last_top_pole_idx];return v,[(.9,v)]
class FakeCore:
 """Only a fixture; actual pinned Flat preparation and decoder functions invoked."""
 _prepare_language_sequence=Flat._prepare_language_sequence;_decoder_query=staticmethod(Flat._decoder_query)
 def __init__(self,s,bad=None):
  self.s=s;self.bad=bad;self.dendritic_plateau_readout=MockRO();self.role_filler_binder=types.SimpleNamespace(rewrite_utterance_to_canonical_for_ca3=lambda raw,*a:raw);self.moe_cortex=types.SimpleNamespace(capture_query_integration=False);self.life=types.SimpleNamespace(hippo=None);self.current=-1;self.steps=[]
 def _require_life(self):return self.life
 def _single_tick_cortical_step(self,q,**kw):self.steps.append(q.clone());return types.SimpleNamespace(active_expert_names=['fixture'])
 _cortical_step=_single_tick_cortical_step
 def encode_text(self,raw):
  if raw==self.s['raw']:return self.s['bpe']['ids']
  clauses=[x['span']['literal']for x in self.s['events']]+[self.s['query']['span']['literal']];self.current=clauses.index(raw);return (self.s['events'][self.current]if self.current<2 else self.s['query'])['standalone_expected_bpe']['ids']
 def clause_content_ids(self,ids):
  if self.bad!='filter' or self.current>=2:return list(ids)
  b=self.s['events'][self.current];site=protected(b,list(ids))['fields']['sender.ref']['expected_sites'][0];return list(ids[:site])+list(ids[site+1:])
 def compute_stimulus_vec64(self,ids):return torch.eye(64)[self.current].clone()
 def compute_clause_attractor_poles(self,raw):
  raw=self.role_filler_binder.rewrite_utterance_to_canonical_for_ca3(raw,None);out=[]
  for cl in raw.split('; '):
   ids=self.clause_content_ids(self.encode_text(cl));q=self.compute_stimulus_vec64(ids);s=self.dendritic_plateau_readout._compute_cortical_sdr2048(ids,normalize=False);p,info=self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(q,q_sdr2048=s,recent_poles=[]);out.append(p)
  if self.bad=='query':return [out[0],out[2]]
  if self.bad=='copy':return [out[0].clone(),out[1]]
  return out[:2]
 def run(self):
  self.encode_text(self.s['raw']);p=self.compute_clause_attractor_poles(self.s['raw']);self._prepare_language_sequence(p[0],p,fast=True);return p,self._decoder_query(p[0],p)
class Tests(unittest.TestCase):
 def test_exact_native_component_stock_reverse(self):
  out=[]
  for mode in ('stock','reverse'):
   c=FakeCore(SOURCE);logs=[]
   with ChronologyScope(c,SOURCE,logs.append,mode).scope()as w:
    poles,q=c.run();self.assertTrue(w.prepared and w.decoded and w.full_bpe_ok);self.assertEqual([x['row']for x in w.selected],[0,1]);self.assertTrue(all(x['protected']['overall']for x in w.selected))
   self.assertEqual(len(c.steps),3);self.assertTrue(torch.equal(c.steps[0],poles[0 if mode=='stock'else 1]));self.assertTrue(torch.equal(c.steps[1],poles[1 if mode=='stock'else 0]));out.append(q);self.assertNotIn('compute_clause_attractor_poles',vars(c))
  self.assertTrue(torch.equal(out[0],out[1]))
 def test_refusal_query_or_clone(self):
  for bad in ('query','copy'):
   c=FakeCore(SOURCE,bad);logs=[]
   with ChronologyScope(c,SOURCE,logs.append,'reverse').scope()as w:poles,q=c.run();self.assertIsNone(w.selected);self.assertFalse(w.decoded)
   self.assertTrue(torch.equal(c.steps[0],poles[0]));self.assertTrue(any(x['stage']=='chronology_refused'for x in logs))
 def test_missing_actual_protected_no_cue(self):
  c=FakeCore(SOURCE,'filter');logs=[];called=[]
  with ChronologyScope(c,SOURCE,logs.append,'bridge',lambda *a:called.append(1)).scope()as w:poles,q=c.run();self.assertTrue(w.prepared);self.assertFalse(all(x['protected']['overall']for x in w.selected))
  self.assertFalse(called)
 def test_no_physical_receipt_no_admission(self):
  c=FakeCore(SOURCE);logs=[]
  with ChronologyScope(c,SOURCE,logs.append).scope():c.run()
  self.assertIsNone(observation_from_receipts(SOURCE,logs,{'owner_after':'x','W_after':'y','events':[]},'x','y'))
  cert=PACKET['certificate'];z=paired_physical_audit(cert,[],{},{});self.assertEqual(len(z),72);self.assertFalse(any(x['qualified']for x in z))
 def test_observation_gate_held_and_no_groups(self):
  logs=[];self.assertIsNone(qualify_and_fit([],logs.append));self.assertEqual(logs[-1]['kind'],'abstain')
  z=np.eye(64);o=Observation('fixture','1'*64,2,'heldout','Dawn',('A','B'),(0,1),z[0],z[1],'2'*64,'3'*64);self.assertIsNone(qualify_and_fit([o],logs.append));self.assertIn('held',logs[-1]['reason'])
 def test_model_and_norm(self):
  r=np.random.default_rng(42);x=r.normal(size=64);y=r.normal(size=64)
  for m in ('adaptive','fixed','dense','frozen','deranged'):
   b=PoleBridge(m);self.assertAlmostEqual(b.write(x,y),.01,places=10);self.assertEqual(b.matrix().shape,(64,64))
  b=PoleBridge('adaptive');b.write(x,y);q=torch.tensor(r.normal(size=64),dtype=torch.float32);p=torch.tensor(x,dtype=torch.float32);self.assertIs(bounded_cue(None,q,p),q)
  for mode in ('bridge','rotated'):
   z=bounded_cue(b,q,p,mode);self.assertAlmostEqual(float(z.norm()),float(q.norm()),places=5);self.assertAlmostEqual(float(torch.acos(torch.dot(z/z.norm(),q/q.norm()))),.1,places=5)
if __name__=='__main__':unittest.main()
